"""Text rendering engine.

Design constraints that drive this file:

* Never rasterise text per frame.  All glyphs are prerendered **once** into an
  alpha atlas (`GlyphAtlas`) and the per-frame work is pure numpy compositing.
* Everything is vectorised: a frame is ~80x30 cells = 2400 glyph blits, which is
  far too many Python-level blits to stay above 10 FPS, so the frame is assembled
  with reshape/broadcast + a single masked blend.

Pipeline per frame (see `TextRenderer.render`):

    resize -> per-cell luma / colour / Sobel orientation -> pick glyph index
    per cell (background ramp | category vocabulary | edge direction)
    -> assemble (rows, cols, tile_h, tile_w) alpha block
    -> one blend against the per-cell background colour

The output frame is always `cols*tile_w x rows*tile_h`, which is the working
resolution times `scale` -- analysis stays cheap at 640x360 while the glyphs are
rasterised big enough to actually read.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from charset import CJK, MONO, CharSet

# ---------------------------------------------------------------------------
# Atlas
# ---------------------------------------------------------------------------



def split_font_spec(spec: str):
    """`path` or `path#wght=700` -> (path, weight|None).

    A variable font holds every weight in one file, so a weight variant cannot be
    expressed as a path -- it has to be selected through the variation axis.
    """
    if "#" in spec:
        path, _, query = spec.partition("#")
        weight = None
        for part in query.split(","):
            if part.startswith("wght="):
                weight = float(part[5:])
        return path, weight
    return spec, None


def load_font(spec: str, size: int):
    path, weight = split_font_spec(spec)
    font = ImageFont.truetype(path, size)
    if weight is not None:
        try:
            font.set_variation_by_axes([weight])
        except Exception:
            pass
    return font


def _fit_font_size(font_path: str, samples: Sequence[str], max_w: int, max_h: int,
                   fill: float = 0.96) -> int:
    """Largest font size whose widest/tallest sample glyph still fits the tile."""
    lo, hi = 4, max(8, max_h * 2)
    best = lo
    for _ in range(8):  # binary search
        mid = (lo + hi) // 2
        try:
            font = load_font(font_path, mid)
        except OSError:
            return max(6, int(max_h * 0.7))
        img = Image.new("L", (max_w * 4, max_h * 4), 0)
        d = ImageDraw.Draw(img)
        ok = True
        for ch in samples:
            if ch == " ":
                continue
            l, t, r, b = d.textbbox((0, 0), ch, font=font)
            if (r - l) > max_w * fill or (b - t) > max_h * fill:
                ok = False
                break
        if ok:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
        if lo > hi:
            break
    return max(4, best)


@dataclass(frozen=True)
class Level:
    """One typographic step: a size multiplier plus a font weight variant.

    Levels are the *only* thing that varies across cells, so adding weight here
    gives the frame a real type hierarchy (small light grey background, big bold
    objects) instead of the uniform "same font, different letter" look.
    """
    size: float = 1.0
    variant: str = "regular"


def parse_levels(raw) -> List[Level]:
    """Accept [0.9, 1.0] / [{"size":1.0,"variant":"bold"}] / [Level(...)] alike."""
    out: List[Level] = []
    for item in raw:
        if isinstance(item, Level):
            out.append(item)
        elif isinstance(item, (int, float)):
            out.append(Level(float(item), "regular"))
        else:
            out.append(Level(float(item.get("size", 1.0)), str(item.get("variant", "regular"))))
    return out or [Level(1.0, "regular")]


class GlyphAtlas:
    """Prerendered alpha tiles.

    Layout: `alpha[level * n_glyphs + glyph_index]` is a (tile_h, tile_w) uint8
    coverage map.  A per-cell (level, glyph) pair is therefore a single flat
    index -- one gather assembles the whole frame's alpha.

    Tiles are rendered at 4x and box-filtered down, which is where the anti
    aliasing comes from -- draw.text() is never called during playback.
    """

    SUPERSAMPLE = 4

    def __init__(self, cs: CharSet, font_paths: Dict[str, str], tile_w: int, tile_h: int,
                 levels: Sequence, cache_dir: str | None = None, verbose: bool = True,
                 angles: Sequence[float] = (0.0,), rot_fit: bool = True,
                 fill: float = 0.96):
        self.cs = cs
        self.font_paths = font_paths
        self.tile_w = int(tile_w)
        self.tile_h = int(tile_h)
        self.levels = parse_levels(levels)
        # Orientation buckets.  A glyph whose baseline follows the local contour
        # tangent makes the type *flow* along the form instead of sitting in a
        # grid.  Index 0 must always be 0 degrees (the unrotated fallback).
        self.angles = [float(a) for a in angles] or [0.0]
        self.rot_fit = bool(rot_fit)
        # How much of the tile the ink is allowed to occupy: the typographic
        # "tracking" lever.  Display sizes get ~1.0 (tight), body cells a little
        # less (looser), so big and small read as different *kinds* of type.
        self.fill = float(fill)
        self.n_angles = len(self.angles)
        self.n_glyphs = len(cs)
        self.verbose = verbose
        self.build_ms = 0.0
        self.cache_hit = False
        self._cache_dir = cache_dir
        self.alpha = self._load_or_build()

    # -- cache -----------------------------------------------------------
    def _key(self) -> str:
        h = hashlib.sha1()
        h.update(b"atlas-v5|")            # bump when the rasteriser changes
        h.update(self.cs.symbols.encode("utf-8"))
        h.update(f"{self.tile_w}x{self.tile_h}|{self.levels}|{self.angles}|{self.rot_fit}"
                 f"|{self.fill}".encode())
        for k in sorted(self.font_paths):
            full = self.font_paths[k]
            p = split_font_spec(full)[0]
            h.update(f"spec:{k}={full}|".encode())     # includes #wght=NNN
            try:
                st = os.stat(p)
                h.update(f"{k}:{p}:{st.st_size}:{int(st.st_mtime)}".encode())
            except OSError:
                h.update(f"{k}:{p}:missing".encode())
        return h.hexdigest()[:16]

    def _load_or_build(self) -> np.ndarray:
        os.makedirs(self._cache_dir, exist_ok=True) if self._cache_dir else None
        path = os.path.join(self._cache_dir, f"atlas_{self._key()}.npz") if self._cache_dir else None
        if path and os.path.exists(path):
            try:
                with np.load(path) as z:
                    arr = z["alpha"]
                if arr.shape == (self.n_angles * len(self.levels) * self.n_glyphs,
                                 self.tile_h, self.tile_w):
                    self.cache_hit = True
                    return arr
            except Exception:
                pass
        t0 = time.perf_counter()
        arr = self._build()
        self.build_ms = (time.perf_counter() - t0) * 1000.0
        if path:
            try:
                np.savez_compressed(path, alpha=arr)
            except OSError:
                pass
        return arr

    # -- build -----------------------------------------------------------
    def font_for(self, font_key: str, variant: str) -> str:
        """Resolve a weight variant, falling back to the regular face."""
        return self.font_paths.get(f"{font_key}@{variant}") or self.font_paths[font_key]

    def _build(self) -> np.ndarray:
        ss = self.SUPERSAMPLE
        tw, th = self.tile_w, self.tile_h
        n_lev = len(self.levels)

        by_font: Dict[str, List[int]] = {}
        for i, ch in enumerate(self.cs.symbols):
            by_font.setdefault(self.cs.font_key[i], []).append(i)
        samples = {
            MONO: ["M", "W", "@", "#", "%"],
            CJK: ["墨", "国", "田", "文", "影"],
        }
        # fit a base size per (font, weight): bold faces are wider, so they need
        # their own fit or they clip inside the tile
        base_size: Dict[Tuple[str, str], int] = {}
        for lev in self.levels:
            for fk, idxs in by_font.items():
                if (fk, lev.variant) in base_size:
                    continue
                fpath = self.font_for(fk, lev.variant)
                sample_chars = [c for c in samples.get(fk, []) if c in self.cs.symbols]
                if not sample_chars:
                    sample_chars = [self.cs.symbols[i] for i in idxs[:24]
                                    if self.cs.symbols[i] != " "]
                base_size[(fk, lev.variant)] = _fit_font_size(
                    fpath, sample_chars or ["M"], tw, th, self.fill)

        if self.verbose:
            pretty = ", ".join(f"{l.size:.2f}/{l.variant}" for l in self.levels)
            print(f"[atlas] tile {tw}x{th} levels=[{pretty}] "
                  f"base_sizes={ {f'{k[0]}/{k[1]}': v for k, v in base_size.items()} } "
                  f"glyphs={self.n_glyphs}")

        alpha = np.zeros((self.n_angles * n_lev * self.n_glyphs, th, tw), dtype=np.uint8)
        big = Image.new("L", (tw * ss, th * ss), 0)
        draw = ImageDraw.Draw(big)
        cx, cy = tw * ss / 2.0, th * ss / 2.0

        # A rotated glyph's bounding box grows; either shrink the face so the
        # rotated ink still fits the tile (`rot_fit`) or keep the stroke weight
        # and let the tile crop the corners.  Shrinking preserves tone, cropping
        # preserves stroke weight -- wet finger in the air, we keep the ink.
        for ai, ang in enumerate(self.angles):
            th_r = math.radians(ang)
            ca, sa = abs(math.cos(th_r)), abs(math.sin(th_r))
            for lev_i, lev in enumerate(self.levels):
                fonts: Dict[str, ImageFont.FreeTypeFont] = {}
                for fk in by_font:
                    base = base_size[(fk, lev.variant)]
                    scale = lev.size
                    if ang and self.rot_fit:
                        # largest glyph ink at this level, from the fit samples
                        w_ink = max(4.0, base * 0.62 * lev.size)
                        h_ink = max(4.0, base * 0.92 * lev.size)
                        box_w = w_ink * ca + h_ink * sa
                        box_h = w_ink * sa + h_ink * ca
                        scale *= min(1.0, (tw * 0.98) / box_w, (th * 0.98) / box_h)
                    fonts[fk] = load_font(
                        self.font_for(fk, lev.variant),
                        max(4, int(round(base * scale * ss))))
                for gi, ch in enumerate(self.cs.symbols):
                    if ch == " ":
                        continue
                    font = fonts[self.cs.font_key[gi]]
                    draw.rectangle([0, 0, tw * ss, th * ss], fill=0)
                    l, t, r, b = draw.textbbox((0, 0), ch, font=font)
                    x = (tw * ss - (r - l)) / 2.0 - l
                    y = (th * ss - (b - t)) / 2.0 - t
                    draw.text((x, y), ch, font=font, fill=255)
                    src = big if not ang else big.rotate(ang, resample=Image.BICUBIC,
                                                          center=(cx, cy))
                    small = np.asarray(src, dtype=np.uint8)
                    alpha[((ai * n_lev) + lev_i) * self.n_glyphs + gi] = cv2.resize(
                        small, (tw, th), interpolation=cv2.INTER_AREA)
        return alpha


# ---------------------------------------------------------------------------
# Detection container
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    """Per-category grid coverage, ready for the renderer."""
    cat_cov: Dict[str, np.ndarray]          # cat -> (rows, cols) float32 in [0,1]
    counts: Dict[str, int]                  # cat -> instance count
    # (rows, cols) int32, cell -> instance index (-1 = background).  Lets the
    # layout distribute headlines per *person* instead of per frame.
    inst_map: np.ndarray | None = None
    boxes: List[Tuple[int, int, int, int, str, float]] = None
    age: int = 0                            # frames since the last real inference
    infer_ms: float = 0.0

    @property
    def n_instances(self) -> int:
        return 0 if self.inst_map is None else int(self.inst_map.max()) + 1

    @property
    def total(self) -> int:
        return sum(self.counts.values())


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------


class TextRenderer:
    def __init__(self, cs: CharSet, cfg: dict, font_paths: Dict[str, str],
                 work_w: int = 640, work_h: int = 360, scale: int = 2,
                 cache_dir: str | None = None, verbose: bool = True,
                 hud: bool = True, tonemap: str = "clahe", hud_label: str = ""):
        r = cfg["render"]
        self.cs = cs
        self.style = cs.style
        self.work_w, self.work_h = int(work_w), int(work_h)
        self.base_cw = int(r.get("base_cell_w", 8))
        self.base_ch = int(r.get("base_cell_h", 12))
        self.scale = int(scale)
        self.cols = max(1, self.work_w // self.base_cw)
        self.rows = max(1, self.work_h // self.base_ch)
        self.tile_w = self.base_cw * self.scale
        self.tile_h = self.base_ch * self.scale
        self.out_w = self.cols * self.tile_w
        self.out_h = self.rows * self.tile_h
        self.hud = hud
        self.hud_label = hud_label
        self.font_paths = font_paths

        self.edge_thr = float(r.get("edge_threshold", 42.0))
        self.obj_cov_thr = float(r.get("object_coverage", 0.34))
        self.alpha_floor = int(r.get("glyph_dark_threshold", 6))
        self.tonemap = tonemap
        self._clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
        self._kernel3 = np.ones((3, 3), np.uint8)

        art = dict(cfg.get("art", {}))
        art.update(self.style.get("art", {}))       # per-style override wins
        self.art = art
        self.art_on = bool(art.get("enabled", False))

        # --- glyph rotation: make the type flow along the local contour -----
        rot = dict(cfg.get("rotation", {}))
        rot.update(self.style.get("rotation", {}))
        self.rot_on = bool(rot.get("enabled", False))
        self.rot_buckets = max(2, int(rot.get("buckets", 5)))
        self.rot_max_angle = float(rot.get("max_angle", 40.0))
        self.rot_edge_min = float(rot.get("edge_min", 40.0))
        self.rot_smooth = int(rot.get("smooth", 1))
        self.rot_objects = bool(rot.get("objects", True))
        self.rot_strength = float(rot.get("strength", 1.0))
        # A glyph fully aligned to a *vertical* contour is simply a sideways
        # glyph -- it reads as "rotated character", not as flow, and CJK loses
        # its shape.  So we do not align to the tangent; we let the glyph LEAN
        # toward it, within +/- max_angle.  That keeps the type readable while
        # still bending with the form.
        n = self.rot_buckets
        self.rot_math_angles = np.linspace(-self.rot_max_angle, self.rot_max_angle, n)
        self.rot_pil_angles = [-a for a in self.rot_math_angles] if self.rot_on else [0.0]
        self.rot_step = (2.0 * self.rot_max_angle / (n - 1)) if n > 1 else 1.0

        levels = parse_levels(self.style.get("glyph_levels", [1.0]))
        self.levels = levels
        self.bg_span = int(self.style.get("bg_level_span", 1))
        self.lev_obj = int(self.style.get("object_level", len(levels) - 1))

        self.atlas = GlyphAtlas(cs, font_paths, self.tile_w, self.tile_h, levels,
                                cache_dir=cache_dir, verbose=verbose,
                                angles=self.rot_pil_angles,
                                rot_fit=bool(rot.get("rot_fit", True)))

        # category -> slot index (slot order is stable for the whole run)
        self.cats = cs.category_list()
        self.cat_slot = {c: i for i, c in enumerate(self.cats)}
        self.n_cats = len(self.cats)
        self.cat_words = [cs.cat_words[c] for c in self.cats]
        self.unified_words = cs.unified_idx if self.style.get("object_words") == "unified" else None
        self.cat_colors_bgr = np.array(
            [cs.color_of(c)[::-1] for c in self.cats], dtype=np.float32)

        # reusable scratch buffers; tile index = ((angle*n_lev)+level)*n_glyphs+glyph
        self._n_lev = len(levels)
        self._n_ang = self.atlas.n_angles
        self._lut = self.atlas.alpha.reshape(self._n_ang, self._n_lev, self.atlas.n_glyphs,
                                             self.tile_h, self.tile_w)
        self.cell_bgr = np.zeros((self.rows, self.cols, 3), np.uint8)
        self._hud_on = hud

        self._build_art_tables(art)

        # final-output typesetting pass (2x2 / 3x3 / 4x4 -> one big glyph)
        from typeset import Typesetter
        self.typeset = Typesetter(cs, cfg, font_paths, self.tile_w, self.tile_h,
                                  cache_dir=cache_dir, verbose=verbose)
        if self.typeset.enabled:
            self.typeset.prepare(self.rows, self.cols)
        self._space_glyph = int(cs.ramp_idx[0])            # blank tile
        self._blocks = []
        self._obj_hint = np.zeros((self.rows, self.cols), dtype=bool)

        # --- animation: cross-fade a cell into its new glyph ----------------
        # Only fires on *real* changes (a cell crossed a ramp boundary, an object
        # was detected/left).  Animating every cell continuously is what turns
        # ASCII video into boiling noise, so the animation is event-driven and
        # short: 2 frames at 12 fps = 170 ms.
        mot = dict(cfg.get("motion", {}))
        mot.update(self.style.get("motion", {}))
        self.mot_on = bool(mot.get("enabled", False))
        self.mot_gain = float(mot.get("gain", 7.0))
        self.mot_ema = float(mot.get("ema", 0.45))
        self.mot_thr = float(mot.get("threshold", 0.30))
        self.mot_rel = float(mot.get("relative", 1.6))
        self.mot_level = int(mot.get("level_boost", 1))
        self.mot_word = int(mot.get("object_word_boost", 1))
        self.mot_dead = float(mot.get("deadband", 0.08))
        # Frame differencing only fires on the *silhouette* of a moving object
        # (its interior is uniform, so those cells barely change).  A max-filter
        # spreads the hit across the whole moving body, which is what "this
        # person is moving" should mean.
        self.mot_spread = int(mot.get("spread", 2))
        self._mot_kernel = np.ones((2 * self.mot_spread + 1, 2 * self.mot_spread + 1), np.uint8)
        self._prev_bright = None
        self._motion = None
        self._prev_moving = np.zeros((self.rows, self.cols), np.int32)

        anim = dict(cfg.get("animation", {}))
        xf = dict(anim.get("crossfade", {}))
        self.xf_on = bool(xf.get("enabled", False))
        self.xf_frames = max(1, int(xf.get("frames", 2)))
        self._xf_prev = None
        self._xf_mix = None

    # -- art direction tables (all precomputed once) ----------------------
    def _build_art_tables(self, art: dict) -> None:
        rows, cols = self.rows, self.cols

        # filmic-ish tone curve as a 256-entry LUT -> applied to the tiny
        # (rows, cols, 3) cell array, so grading the whole frame is ~free
        curve = art.get("curve", {}) if self.art_on else {}
        lift = float(curve.get("lift", 0.0))
        gamma = float(curve.get("gamma", 1.0))
        gain = float(curve.get("gain", 1.0))
        x = np.arange(256, dtype=np.float32) / 255.0
        y = np.power(np.clip(x * gain + lift / 255.0, 0, 1), gamma if gamma > 0 else 1.0)
        y = np.clip(y, 0, 1)
        self._curve_lut = (y * 255.0).astype(np.uint8)      # for colour
        # The master tonal control.  Grading *brightness* (not just colour) is what
        # buys negative space: crush the shadows and the ramp genuinely selects
        # spaces instead of mid-weight glyphs.
        self._curve_f = y.astype(np.float32)
        self._curve_active = self.art_on and (abs(gamma - 1.0) > 1e-3
                                              or abs(gain - 1.0) > 1e-3 or lift != 0.0)

        # duotone: shadows and highlights get *designed* colours instead of the
        # raw (muddy) video chroma -> this is what makes the frame look graded
        duo_s = art.get("duotone_shadow", [0, 0, 0])
        duo_l = art.get("duotone_light", [255, 255, 255])
        self._duo_shadow = np.array(duo_s[::-1], dtype=np.float32)   # RGB -> BGR
        self._duo_light = np.array(duo_l[::-1], dtype=np.float32)
        self._duo_mix = float(art.get("duotone_mix", 0.0)) if self.art_on else 0.0

        # --- how the *text* is coloured -------------------------------------
        # "source"  : inherit the video's own chroma (per-cell) -> a patchwork of
        #             hues, which fights the typography
        # "duotone" : one designed hue family, position on the ramp set purely by
        #             luma -> every glyph of equal brightness is the same colour
        # "single"  : one flat ink for the whole frame; the image is carried by
        #             glyph density alone (classic letterpress ASCII)
        self.text_color = str(art.get("text_color", "duotone")) if self.art_on else "source"
        self.ink = np.array(list(art.get("ink", [238, 230, 210]))[::-1], dtype=np.float32)
        self.ink_floor = float(art.get("ink_floor", 0.16)) if self.art_on else 0.0
        self.object_keep_color = bool(art.get("object_keep_color", True))
        self.object_ink_boost = float(art.get("object_ink_boost", 1.25))

        # vignette at *cell* resolution: visually identical to a per-pixel one,
        # costs 2400 multiplies instead of 2.7M
        vig = float(art.get("vignette", 0.0)) if self.art_on else 0.0
        yy = np.linspace(-1.0, 1.0, rows, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, cols, dtype=np.float32)[None, :]
        rad = np.sqrt(np.maximum(0.0, 1.0 - 0.62 * (xx * xx + yy * yy)))
        self._vignette = (1.0 - vig * (1.0 - rad))[..., None].astype(np.float32)

        # bloom params (per-pixel post pass, done at 1/4 resolution)
        self.bloom = float(art.get("bloom", 0.0)) if self.art_on else 0.0
        self.bloom_thr = int(art.get("bloom_threshold", 145))
        self.bloom_sigma = float(art.get("bloom_sigma", 2.2))

        # temporal stabilisation
        self.temporal_ema = float(art.get("temporal_ema", 0.0)) if self.art_on else 0.0
        self.temporal_deadband = float(art.get("temporal_deadband", 0.12))
        self.mask_ema = float(art.get("mask_ema", 0.0)) if self.art_on else 0.0
        self._pos = None                                   # smoothed ramp position
        self._cov = None                                   # smoothed mask coverage
        self._hud_static = None
        self._ink = (238, 240, 242)
        self._dim = (128, 134, 142)

    # -- analysis --------------------------------------------------------
    def analyze(self, frame_bgr: np.ndarray):
        """Frame -> per-cell luma (raw + tone mapped), colour, edge orientation.

        Tone mapping matters more than it looks: the ramp is a *perceptual*
        mapping, so feeding it raw luma of a dim indoor clip collapses the whole
        frame into the first three ramp characters.  CLAHE on the 640x360 luma
        plane costs ~1 ms and is what makes dark footage readable as text.
        """
        small = cv2.resize(frame_bgr, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self.tonemap == "clahe":
            gray_t = self._clahe.apply(gray)
        elif self.tonemap == "percentile":
            lo, hi = np.percentile(gray, (2.0, 98.0))
            if hi - lo < 12:
                lo, hi = float(gray.min()), float(max(gray.max(), gray.min() + 12))
            gray_t = np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255
                             ).astype(np.uint8)
        else:
            gray_t = gray

        rows, cols = self.rows, self.cols
        bright = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
        bright_t = cv2.resize(gray_t, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
        cell_bgr = cv2.resize(small, (cols, rows), interpolation=cv2.INTER_AREA)

        gx = cv2.Sobel(gray_t, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_t, cv2.CV_32F, 0, 1, ksize=3)
        cgx = cv2.resize(gx, (cols, rows), interpolation=cv2.INTER_AREA)
        cgy = cv2.resize(gy, (cols, rows), interpolation=cv2.INTER_AREA)
        emag = cv2.magnitude(cgx, cgy)

        if self.mot_on:
            # Per-cell frame difference, EMA smoothed.  The threshold is made
            # RELATIVE to the frame's median motion: with a moving camera the
            # whole frame differs, and an absolute threshold would light up every
            # cell and turn "motion" into a global brightness change.
            if self._prev_bright is None:
                self._motion = np.zeros_like(bright)
            else:
                d = np.abs(bright - self._prev_bright) * (self.mot_gain / 255.0)
                self._motion = (d if self._motion is None else
                                self._motion * (1.0 - self.mot_ema) + d * self.mot_ema)
                if self.mot_spread > 0:
                    self._motion = cv2.dilate(self._motion, self._mot_kernel)
            self._prev_bright = bright
        return bright, bright_t, cell_bgr, emag, cgx, cgy

    def orientation(self, cgx: np.ndarray, cgy: np.ndarray, emag: np.ndarray) -> np.ndarray:
        """Per-cell glyph rotation bucket, from a smoothed structure tensor.

        Smoothing gx and gy *separately* lets opposing gradients cancel and the
        field flips at random; smoothing the tensor components (Jxx, Jyy, Jxy)
        instead gives one dominant orientation per neighbourhood, which is what
        makes the type flow as a field rather than jitter per cell.
        """
        r = self.rot_smooth
        if r > 0:
            k = (2 * r + 1, 2 * r + 1)
            jxx = cv2.blur(cgx * cgx, k)
            jyy = cv2.blur(cgy * cgy, k)
            jxy = cv2.blur(cgx * cgy, k)
        else:
            jxx, jyy, jxy = cgx * cgx, cgy * cgy, cgx * cgy
        # dominant gradient direction; the contour tangent is 90 degrees off it
        theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
        deg = (np.degrees(theta) + 90.0) % 180.0
        # Map the contour direction to a lean that is CONTINUOUS over the 180
        # degree period: lean = A*sin(2*psi).  Plain clamping is not continuous --
        # a contour at 89 deg would lean left and one at 91 deg right, so adjacent
        # cells mirror each other and the field turns to noise.  With sin(2*psi)
        # diagonal contours lean most, axis-aligned ones stay upright, and there
        # is no seam at vertical.
        psi = ((deg + 90.0) % 180.0) - 90.0                 # (-90, 90]
        signed = self.rot_max_angle * np.sin(2.0 * np.radians(psi)) * self.rot_strength
        signed = np.clip(signed, -self.rot_max_angle, self.rot_max_angle)
        idx = np.rint((signed + self.rot_max_angle) / self.rot_step).astype(np.int32)
        idx = np.clip(idx, 0, self.rot_buckets - 1)
        weak = emag < self.rot_edge_min
        idx = np.where(weak, 0, idx)
        if not self.rot_objects:
            idx = np.where(self._obj_hint, 0, idx)
        return idx

    # -- glyph selection -------------------------------------------------
    def select(self, bright: np.ndarray, bright_t: np.ndarray, emag: np.ndarray,
               cgx: np.ndarray, cgy: np.ndarray, det: Detection | None):
        """Per-cell glyph index, size level, foreground and background colours."""
        cs, rows, cols = self.cs, self.rows, self.cols
        norm = np.clip(bright_t / 255.0, 0.0, 1.0)
        if self._curve_active:
            norm = self._curve_f[np.clip(bright_t, 0, 255).astype(np.uint8)]

        # --- motion ----------------------------------------------------------
        # Motion boosts the *weight* of the type rather than adding more big
        # glyphs: the picture gets heavier where things actually move, and the
        # scarce merged headlines stay scarce.
        moving = np.zeros((rows, cols), dtype=np.int32)
        if self.mot_on and self._motion is not None:
            mo = self._motion
            thr = max(self.mot_thr, float(np.median(mo)) * self.mot_rel)
            moving = (mo > thr).astype(np.int32)
            if self.mot_dead > 0:                      # hysteresis, anti-flicker
                soft = (mo > thr * (1.0 - self.mot_dead)).astype(np.int32)
                moving = np.where(moving > 0, 1, np.where(soft > 0, self._prev_moving, 0))
                self._prev_moving = moving


        # --- background ramp -------------------------------------------------
        # Temporal stabilisation.  A cell whose luma sits near a ramp boundary
        # flips character every frame on its own; multiplied over 2400 cells that
        # reads as "boiling" noise.  An EMA plus a dead-band makes a glyph change
        # only when the tone has actually moved (measured: 3.5% -> <1% of cells
        # changing per frame).
        ramp = cs.ramp_idx
        n_ramp = len(ramp)
        pos_t = norm * (n_ramp - 1)
        if self.temporal_ema > 0.0:
            if self._pos is None:
                self._pos = pos_t.copy()
            else:
                d = pos_t - self._pos
                move = np.abs(d) > self.temporal_deadband
                self._pos = np.where(move, self._pos + self.temporal_ema * d, self._pos)
            pos = self._pos
        else:
            pos = pos_t
        bg_k = np.clip((pos + 0.5).astype(np.int32), 0, n_ramp - 1)
        glyph = ramp[bg_k]

        # --- edge direction ---------------------------------------------------
        if self.style.get("edge_chars", True):
            e = cs.edge_idx  # [| - / \]
            ax, ay = np.abs(cgx), np.abs(cgy)
            vert = ax > 2.0 * ay
            horiz = ay > 2.0 * ax
            diag_bs = (cgx * cgy) > 0
            edge_glyph = np.where(vert, e[0], np.where(horiz, e[1], np.where(diag_bs, e[3], e[2])))
            edge_mask = emag > self.edge_thr
        else:
            edge_glyph = glyph
            edge_mask = np.zeros((rows, cols), dtype=bool)

        # --- object cells -----------------------------------------------------
        obj_mask = np.zeros((rows, cols), dtype=bool)
        cat_slot = np.zeros((rows, cols), dtype=np.int32)
        obj_cov = np.zeros((rows, cols), dtype=np.float32)
        if det is not None:
            stack = np.zeros((self.n_cats, rows, cols), dtype=np.float32)
            for cat, cov in det.cat_cov.items():
                s = self.cat_slot.get(cat)
                if s is not None:
                    stack[s] = cov
            # masks jitter frame to frame (and are only refreshed every N frames);
            # smoothing the coverage grid removes the crawling silhouette edge
            if self.mask_ema > 0.0:
                if self._cov is None:
                    self._cov = stack
                else:
                    a = self.mask_ema
                    self._cov = self._cov * (1.0 - a) + stack * a
                stack = self._cov
            elif self._cov is not None:
                self._cov = None
            peak = stack.max(axis=0)
            if peak.max() > 0:
                cat_slot = stack.argmax(axis=0).astype(np.int32)
                obj_cov = peak
                obj_mask = obj_cov > self.obj_cov_thr
            # per-category word pick by local brightness
            if self.unified_words is not None:
                # style B: one shared bank for every cell -- density and size carry
                # the image, objects are only distinguished by colour and size.
                sel = np.clip((norm * (len(self.unified_words) - 1) + 0.5).astype(np.int32),
                              0, len(self.unified_words) - 1)
                glyph = np.where(obj_mask, self.unified_words[sel], glyph)
            else:
                # Index across the bank in proportion to local luma.  This must
                # scale with len(words) -- a hardcoded 4-rank ladder collapses to
                # "always the last word" as soon as a category has fewer entries.
                for si, words in enumerate(self.cat_words):
                    m = obj_mask & (cat_slot == si)
                    if not m.any():
                        continue
                    nw = len(words)
                    sel = np.clip((norm * (nw - 1) + 0.5).astype(np.int32), 0, nw - 1)
                    if self.mot_on and self.mot_word and nw > 1:
                        # moving objects lean toward the denser end of their bank
                        sel = np.clip(sel + moving * self.mot_word, 0, nw - 1)
                    glyph = np.where(m, words[sel], glyph)

        if self.style.get("edge_over_object", False):
            glyph = np.where(edge_mask, edge_glyph, glyph)
        else:
            glyph = np.where(edge_mask & ~obj_mask, edge_glyph, glyph)

        # --- orientation ------------------------------------------------------
        # Edge cells are excluded: the direction glyphs (| - / \) already encode
        # the contour, so rotating them would cancel their own meaning (a '|' on a
        # vertical contour would be turned into a '-').
        if self.rot_on and self._n_ang > 1:
            self._obj_hint = obj_mask
            ang = self.orientation(cgx, cgy, emag)
            ang = np.where(edge_mask, 0, ang)
        else:
            ang = np.zeros((rows, cols), dtype=np.int32)

        # --- size + weight level ---------------------------------------------
        # dark background = small light face, mid = regular, objects = big bold:
        # the weight axis is what turns a character grid into *typography*.
        span = max(1, min(self.bg_span, len(self.levels)))
        if span > 1:
            level = np.clip((norm * span).astype(np.int32), 0, span - 1)
        else:
            level = np.zeros((rows, cols), dtype=np.int32)
        if self.mot_on and self.mot_level > 0:
            level = np.clip(level + moving * self.mot_level, 0, self._n_lev - 1)
        level = np.where(obj_mask, self.lev_obj, level)

        # --- colours ----------------------------------------------------------
        # ASCII-art logic: the *glyph density* carries luminance, so the glyph
        # colour itself must stay legible everywhere (value floor) while the cell
        # background stays dark.  Otherwise dark footage turns into a black frame.
        cell_bgr = self.cell_bgr
        if self.text_color == "single":
            # one ink for the whole frame: no per-cell colour at all
            fg = np.empty((rows, cols, 3), np.uint8)
            fg[...] = np.clip(self.ink, 0, 255).astype(np.uint8)
        elif self.text_color == "duotone":
            # unified ink family: colour depends on luma only, never on the
            # source chroma -> the type reads as one coherent layer
            t = self.ink_floor + (1.0 - self.ink_floor) * norm
            duo = self._duo_shadow + (self._duo_light - self._duo_shadow) * t[..., None]
            fg = np.clip(duo, 0, 255).astype(np.uint8)
        else:
            fg = self._tint(cell_bgr, float(self.style.get("bg_desat", 0.62)),
                            float(self.style.get("bg_gain", 1.5)),
                            float(self.style.get("bg_vfloor", 105.0)),
                            float(self.style.get("bg_vrange", 70.0)), norm)

        # grade: duotone wash -> vignette, at cell resolution (the tone curve has
        # already been folded into `norm`, which drives both of them)
        if self.art_on and self.text_color == "source":
            if self._duo_mix > 0.0:
                duo = (self._duo_shadow + (self._duo_light - self._duo_shadow)
                       * norm[..., None]).astype(np.float32)
                fg = np.clip(fg.astype(np.float32) * (1.0 - self._duo_mix)
                             + duo * self._duo_mix, 0, 255).astype(np.uint8)

        if obj_mask.any():
            if self.object_keep_color:
                ocolor = self.cat_colors_bgr[cat_slot].astype(np.float32)
                v = np.clip(np.max(ocolor, axis=-1) * (0.80 + 0.40 * norm), 0, 255)
                v = np.maximum(v, float(self.style.get("obj_vfloor", 175.0)))
                scale = (v / np.maximum(ocolor.max(axis=-1), 1.0))[..., None]
                ocolor = np.clip(ocolor * scale, 0, 255).astype(np.uint8)
            else:
                # monochrome mode: objects are set apart by *brightness* on the
                # same ink family, not by hue
                ocolor = np.clip(self.ink * self.object_ink_boost, 0, 255).astype(np.uint8)
                ocolor = np.broadcast_to(ocolor, (rows, cols, 3)).copy()
            if self.style.get("outline", True):
                # silhouette emphasis: the mask border pops toward white so the
                # detected shape is readable even where the text is dense.
                core = cv2.erode(obj_mask.astype(np.uint8), self._kernel3, iterations=1)
                border = obj_mask & (core == 0)
                if border.any():
                    mix = float(self.style.get("outline_mix", 0.55))
                    oc = ocolor.astype(np.float32) * (1.0 - mix) + 255.0 * mix
                    ocolor = np.where(border[..., None],
                                      np.clip(oc, 0, 255).astype(np.uint8), ocolor)
            # objects keep the strongest ink in the frame: they are the accent
            fg = np.where(obj_mask[..., None], ocolor, fg)

        # vignette last, so it applies to background and object ink alike
        if self.art_on:
            fg = np.clip(fg.astype(np.float32) * self._vignette, 0, 255).astype(np.uint8)
        darken = float(self.style.get("bg_glyph_darken", 0.2))
        bg = (fg.astype(np.float32) * darken).astype(np.uint8)

        # --- typesetting: merge cells into big glyphs -------------------------
        # Planned here (it needs the smoothed luma and the object mask) but
        # painted after compositing.  Claimed cells are blanked in the base layer
        # so the big glyph replaces them instead of sitting on top of them.
        blocks = []
        if self.typeset.enabled:
            blocks, claimed = self.typeset.plan(norm, obj_mask, cat_slot, self.n_cats)
            if blocks:
                glyph = np.where(claimed, self._space_glyph, glyph)
        self._blocks = blocks

        return (glyph.astype(np.int32), level.astype(np.int32), fg, bg, obj_mask, obj_cov,
                ang)

    # -- colour helper ---------------------------------------------------
    @staticmethod
    def _tint(cell_bgr: np.ndarray, sat: float, gain: float, vfloor: float,
              vrange: float, norm: np.ndarray) -> np.ndarray:
        """Desaturate, gain, then clamp the HSV *value* floor so glyphs stay visible."""
        hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= sat
        v = hsv[..., 2] * gain
        v = np.maximum(v, vfloor + vrange * norm)
        hsv[..., 2] = np.clip(v, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # -- compositing -----------------------------------------------------
    def composite(self, glyph: np.ndarray, level: np.ndarray, fg: np.ndarray,
                  bg: np.ndarray, ang: np.ndarray | None = None) -> np.ndarray:
        """One vectorised blend pass -- no per-cell Python loop, no text calls."""
        rows, cols = self.rows, self.cols
        tw, th = self.tile_w, self.tile_h
        if ang is None:
            ang = np.zeros((rows, cols), np.int32)

        if self._n_ang > 1:
            flat_idx = ((ang * self._n_lev + level) * self.atlas.n_glyphs + glyph).ravel()
        else:
            flat_idx = (level * self.atlas.n_glyphs + glyph).ravel()
        a = self._lut.reshape(-1, th, tw)[flat_idx]           # (rows*cols, th, tw)
        a = a.reshape(rows, cols, th, tw).transpose(0, 2, 1, 3).reshape(self.out_h, self.out_w)

        bg_t = np.repeat(np.repeat(bg, th, axis=0), tw, axis=1)
        canvas = np.ascontiguousarray(bg_t)
        m = a >= self.alpha_floor
        if not m.any():
            return canvas
        fg_t = np.repeat(np.repeat(fg, th, axis=0), tw, axis=1)

        idx = np.flatnonzero(m.ravel())
        av = a.ravel()[idx].astype(np.uint16)[:, None]
        c = canvas.reshape(-1, 3)
        f = fg_t.reshape(-1, 3)
        cb = c[idx].astype(np.uint16)
        cf = f[idx].astype(np.uint16)
        t = cb * (255 - av) + cf * av
        # branchless //255 (exact for t < 65536) -- integer division here was ~20%
        # of the whole render budget
        c[idx] = ((t + (t >> 8) + 1) >> 8).astype(np.uint8)
        return canvas

    # -- cross-fade ------------------------------------------------------
    def composite_fade(self, canvas: np.ndarray, glyph, level, ang, fg, bg) -> None:
        """Re-draw only the cells that are mid-transition, as a two-tile blend.

        Cheap by construction: a normal frame has 1-4% of cells changing, so this
        touches ~50-100 cells instead of all 2400, and the untouched fast path
        above is unchanged.
        """
        if self._xf_prev is None:
            self._xf_prev = (glyph, level, ang, fg, bg)
            self._xf_mix = np.ones((self.rows, self.cols), np.float32)
            return

        pg, pl, pa, pfg, pbg = self._xf_prev
        changed = (glyph != pg) | (level != pl) | (ang != pa)
        self._xf_mix = np.where(changed, 0.0,
                                np.minimum(1.0, self._xf_mix + 1.0 / self.xf_frames))
        self._xf_prev = (glyph, level, ang, fg, bg)

        fading = self._xf_mix < 1.0
        if not fading.any():
            return
        idx = np.flatnonzero(fading.ravel())
        th, tw = self.tile_h, self.tile_w
        lut = self._lut.reshape(-1, th, tw)
        n_g = self.atlas.n_glyphs
        flat_c = ((ang * self._n_lev + level) * n_g + glyph).ravel()[idx]
        flat_p = ((pa * self._n_lev + pl) * n_g + pg).ravel()[idx]
        a_cur = lut[flat_c].astype(np.uint16)[..., None]
        a_prv = lut[flat_p].astype(np.uint16)[..., None]
        fc = fg.reshape(-1, 3)[idx].astype(np.uint16)[:, None, None, :]
        bc = bg.reshape(-1, 3)[idx].astype(np.uint16)[:, None, None, :]
        fp = pfg.reshape(-1, 3)[idx].astype(np.uint16)[:, None, None, :]
        bp = pbg.reshape(-1, 3)[idx].astype(np.uint16)[:, None, None, :]
        cur = (bc * (255 - a_cur) + fc * a_cur) // 255          # uint16 is safe here
        prv = (bp * (255 - a_prv) + fp * a_prv) // 255
        m = self._xf_mix.ravel()[idx].astype(np.float32)[:, None, None, None]
        tiles = np.clip(prv + (cur.astype(np.float32) - prv) * m, 0, 255).astype(np.uint8)
        # one vectorised scatter instead of a per-cell Python loop: on a moving
        # clip up to ~330 cells fade per frame and the loop alone cost 6 ms
        r = (idx // self.cols).astype(np.int32)
        c = (idx % self.cols).astype(np.int32)
        rows_i = (r[:, None, None] * th + np.arange(th)[None, :, None])
        cols_i = (c[:, None, None] * tw + np.arange(tw)[None, None, :])
        canvas[rows_i, cols_i] = tiles

    # -- bloom -----------------------------------------------------------
    def apply_bloom(self, canvas: np.ndarray) -> np.ndarray:
        """Screen-blend a blurred highlight mask back over the frame.

        Done at 1/4 resolution and only on the pixels that actually receive light
        -- a full-frame float pass here would cost more than the whole composite.
        """
        thr = self.bloom_thr
        small = cv2.resize(canvas, (max(1, self.out_w // 4), max(1, self.out_h // 4)),
                           interpolation=cv2.INTER_AREA)
        # keep 3 channels: the glow then carries the highlight's own hue
        bright = cv2.threshold(small, thr, 255, cv2.THRESH_TOZERO)[1]
        if not bright.any():
            return canvas
        blur = cv2.GaussianBlur(bright, (0, 0), self.bloom_sigma)
        add = cv2.resize(blur, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        # saturating additive glow via OpenCV's SIMD path -- the equivalent numpy
        # screen blend costs ~2x more for a difference nobody can see at 0.3
        cv2.addWeighted(canvas, 1.0, add, self.bloom, 0.0, dst=canvas)
        return canvas

    # -- public ----------------------------------------------------------
    def render(self, frame_bgr: np.ndarray, det: Detection | None = None, index: int = 0):
        bright, bright_t, cell_bgr, emag, cgx, cgy = self.analyze(frame_bgr)
        self.cell_bgr = cell_bgr
        glyph, level, fg, bg, obj_mask, obj_cov, ang = self.select(
            bright, bright_t, emag, cgx, cgy, det)
        out = self.composite(glyph, level, fg, bg, ang)
        if self.xf_on:
            self.composite_fade(out, glyph, level, ang, fg, bg)
        if self._blocks:
            self.typeset.paint(out, self._blocks, fg, self.cs.ramp_idx, self.cat_words,
                               self.cat_colors_bgr, self.tile_w, self.tile_h,
                               float(self.style.get("bg_glyph_darken", 0.2)))
        if self.bloom > 0.0:
            out = self.apply_bloom(out)
        if self.hud:
            self.draw_hud(out, det, index)
        return out

    # -- HUD -------------------------------------------------------------
    def draw_hud(self, frame: np.ndarray, det: Detection | None, index: int = 0) -> None:
        """Editorial masthead instead of a solid bar.

        The artwork is dense typography, so HUD text cannot simply sit on top of
        it -- it needs (a) a soft gradient scrim so the masthead has a ground and
        (b) a dark halo around each glyph.  Static parts are rasterised once and
        blitted; only the tally and frame counter are drawn per frame.
        """
        if self._hud_static is None:
            self._build_hud_static()

        s = self.scale
        bot_h = self._hud_bot.shape[0]
        reg = frame[self.out_h - bot_h:]
        np.copyto(reg, (reg * self._hud_keep_b + self._hud_add_b).astype(np.uint8))
        top_h = self._hud_top.shape[0]
        reg = frame[:top_h]
        np.copyto(reg, (reg * self._hud_keep + self._hud_add).astype(np.uint8))

        np.copyto(frame[:top_h], self._hud_top, where=self._hud_top_mask[..., None])
        np.copyto(frame[self.out_h - bot_h:], self._hud_bot,
                  where=self._hud_bot_mask[..., None])

        if det is not None and det.counts:
            items = sorted(det.counts.items(), key=lambda kv: -kv[1])[:4]
            txt = "   ".join(f"{c.upper()} {n}" for c, n in items)
            (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40 * s, 1)
            self._text_halo(frame, txt, (self.out_w - 14 * s - tw, 20 * s), self._ink, 0.40 * s)
        cnt = f"{index:05d}"
        (tw, _), _ = cv2.getTextSize(cnt, cv2.FONT_HERSHEY_SIMPLEX, 0.40 * s, 1)
        self._text_halo(frame, cnt, (self.out_w - 14 * s - tw, self.out_h - 12 * s),
                        self._dim, 0.40 * s)

    # -- hud primitives --------------------------------------------------
    def _text_halo(self, img, text, org, color, scale, halo=(8, 8, 10), off=1):
        x, y = org
        for dx, dy in ((-off, 0), (off, 0), (0, -off), (0, off)):
            cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        halo, 2, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def _spaced(self, img, text, x, y, color, scale, gap):
        for chx in text:
            self._text_halo(img, chx, (x, y), color, scale)
            x += int(cv2.getTextSize(chx, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] + gap)
        return x

    @staticmethod
    def _make_scrim(h: int, w: int, strength: float, from_top: bool):
        """Gradient scrim: full strength behind the masthead, soft edge inward.

        The fade must not start until *below* the text band, otherwise the text
        sits on a mostly-transparent plate and the artwork shows straight through.
        """
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)
        if not from_top:
            t = t[::-1]
        u = np.clip((t - 0.62) / 0.38, 0.0, 1.0)
        a = (strength * (1.0 - u * u * (3.0 - 2.0 * u))).astype(np.float32)[:, None, None]
        keep = (1.0 - a).astype(np.float32)
        add = (np.full((h, w, 3), 6.0, np.float32) * a).astype(np.float32)
        return keep, add

    def _build_hud_static(self) -> None:
        s = self.scale
        W, H = self.out_w, self.out_h
        self._ink = (240, 242, 244)
        self._dim = (150, 156, 164)
        pad, y = 12 * s, 20 * s

        top_h = 32 * s
        top = np.zeros((top_h, W, 3), np.uint8)
        x = self._spaced(top, "TEXTVISION", pad, y, self._ink, 0.42 * s, int(2.6 * s))
        if self.hud_label:
            self._text_halo(top, "/ " + self.hud_label, (x + 6 * s, y), self._dim, 0.40 * s)
        cv2.line(top, (pad, y + 10 * s), (W - pad, y + 10 * s), (96, 102, 110), 1, cv2.LINE_AA)
        self._hud_top = top
        self._hud_top_mask = top.any(axis=2)
        self._hud_keep, self._hud_add = self._make_scrim(top_h, W, 0.86, True)

        bot_h = 28 * s
        bot = np.zeros((bot_h, W, 3), np.uint8)
        cy = bot_h // 2
        for cx in (pad, pad + 20 * s):        # registration marks
            cv2.line(bot, (cx - 5 * s, cy), (cx + 5 * s, cy), self._dim, 1, cv2.LINE_AA)
            cv2.line(bot, (cx, cy - 5 * s), (cx, cy + 5 * s), self._dim, 1, cv2.LINE_AA)
        self._hud_bot = bot
        self._hud_bot_mask = bot.any(axis=2)
        self._hud_keep_b, self._hud_add_b = self._make_scrim(bot_h, W, 0.78, False)
        self._hud_static = True

    @property
    def grid(self) -> str:
        return f"{self.cols}x{self.rows} cells @ {self.tile_w}x{self.tile_h}px -> {self.out_w}x{self.out_h}"
