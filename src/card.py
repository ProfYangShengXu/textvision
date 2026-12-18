"""Card renderer -- "only the people, black on white".

A deliberately different output mode from the dark ASCII field:

* **The background is empty paper.**  No density ramp, no edge glyphs, no
  duotone.  Only cells the detector says are an object get any ink at all, so
  the frame reads as "the AI drew the people and nothing else".
* **Black on white.**  Ink is a single colour, so glyph density is the only
  tonal variable -- the classic print relationship.
* **Transition animation, not a global wave.**  Nothing animates on its own.
  When a cell's glyph actually changes (人 -> 众, or ink arriving / leaving as the
  detector's mask moves), that cell plays a roll-up: the old glyph rises and
  fades out while the new one rises in from below and fades in.  Cells that did
  not change are simply still -- which is why the frame stays readable.
* **Headlines.**  The typesetting pass still runs, so 2x2 .. 5x5 blocks merge
  into single large glyphs, and blocks grow toward each other.

Because so few cells carry ink (only the silhouettes), this path does not need
the full-grid gather of the main renderer: a per-cell blit of a few hundred
tiles is cheaper than compositing 2400 of them.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from charset import CharSet
from action import ActionTracker
from render import Detection, GlyphAtlas, Level, split_font_spec


class CardRenderer:
    def __init__(self, cs: CharSet, cfg: dict, font_paths: Dict[str, str],
                 work_w: int = 640, work_h: int = 360, scale: int = 2,
                 cache_dir: str | None = None, verbose: bool = True,
                 hud: bool = True, hud_label: str = "", tonemap: str = "clahe"):
        c = dict(cfg.get("card", {}))
        self.cfg = c
        self.cs = cs
        self.work_w, self.work_h = int(work_w), int(work_h)
        base_cw = int(cfg.get("render", {}).get("base_cell_w", 8))
        base_ch = int(cfg.get("render", {}).get("base_cell_h", 12))
        self.scale = int(scale)
        self.cols = max(1, self.work_w // base_cw)
        self.rows = max(1, self.work_h // base_ch)
        self.tile_w = base_cw * self.scale
        self.tile_h = base_ch * self.scale
        self.out_w = self.cols * self.tile_w
        self.out_h = self.rows * self.tile_h

        self.paper = np.array(list(c.get("paper", [246, 246, 243]))[::-1], np.uint8)
        self.ink = np.array(list(c.get("ink", [18, 18, 20]))[::-1], np.uint8)
        self.hud = hud
        self.hud_label = hud_label
        self.tonemap = tonemap
        self._clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))

        # headlines: same planner as the dark renderer, but only object cells carry
        # ink here, so every block lands inside a detected silhouette
        from typeset import Typesetter
        self.typeset = Typesetter(cs, cfg, font_paths, self.tile_w, self.tile_h,
                                  cache_dir=cache_dir, verbose=verbose,
                                  with_atlases=False)
        if self.typeset.enabled:
            self.typeset.prepare(self.rows, self.cols)

        # --- one atlas per SIZE, each at a single weight -------------------
        # The weight is a function of how big the glyph is, not of how bright the
        # cell is: every 1x1 in the frame is set at the same weight, every 3x3 at
        # a heavier one, and so on.  That removes the patchwork of stroke widths
        # the luma-driven ladder produced, and makes "bigger" read as "heavier and
        # blacker" instead of just "scaled up".
        # ONE weight and ONE ink for every size: the letterform is identical
        # everywhere, so "bigger" means bigger, not bolder/darker.
        self.weight = int(c.get("weight", 520))
        # Weight ladder.  When `weights` has more than one entry the atlas gets
        # one level per weight and the per-cell luma picks the level -- so tone is
        # carried by stroke weight instead of by swapping characters.
        wl = c.get("weights")
        self.weights = [int(v) for v in wl] if wl else [self.weight]
        self.n_w = len(self.weights)
        we = c.get("weight_edges")
        self.weight_edges = (np.sort(np.array([float(v) for v in we], np.float32))
                             if we else None)
        if self.weight_edges is not None and self.weight_edges.size != self.n_w - 1:
            # keep the two knobs coupled: a mismatch silently shifts every band
            self.weight_edges = np.linspace(0.0, 1.0, self.n_w + 1)[1:-1].astype(np.float32)
        # bright -> heavy by default; set weight_reverse to flip
        self.weight_reverse = bool(c.get("weight_reverse", False))
        self.tracking = {int(k): float(v) for k, v in c.get("tracking", {}).items()}
        self.hero_margin = int(c.get("hero_margin", 0))
        self.ink = np.array(list(c.get("ink", [20, 20, 22]))[::-1], np.uint8)
        # with evolution off no block can ever form, so only the 1x1 atlas is needed
        sizes = sorted(set([1] + ([int(v) for v in self.typeset.sizes]
                                  if self.typeset.enabled else [])))
        self.sizes = sizes
        # font_paths["cjk"] already carries a "#wght=..." suffix from main.py;
        # take the bare file and re-suffix per size
        han = split_font_spec(font_paths.get("cjk", ""))[0]
        extb = font_paths.get("extb", "")          # SimSun-ExtB, for Ext-B ideographs
        self.atlas = {}
        self.alpha = {}
        self.tinted_flat = {}
        self.gray_lut = {}
        t0 = time.perf_counter()
        for n in sizes:
            fps = {}
            for fk in ("mono", "cjk"):
                fps[fk] = f"{han}#wght={self.weights[0]}"
                for i, w in enumerate(self.weights):
                    fps[f"{fk}@w{i}"] = f"{han}#wght={w}"
            if extb:
                fps["extb"] = extb
                for i in range(self.n_w):
                    fps[f"extb@w{i}"] = extb
            levels = [Level(1.0, f"w{i}") for i in range(self.n_w)]
            self.atlas[n] = GlyphAtlas(cs, fps, self.tile_w * n, self.tile_h * n,
                                       levels, cache_dir=cache_dir, verbose=False,
                                       fill=self.tracking.get(n, 0.96))
            al = self.atlas[n].alpha            # (n_w * n_glyphs, nh, nw)
            self.alpha[n] = al
            ink = self.ink
            wgt = np.arange(256, dtype=np.float32) / 255.0
            gl = np.clip(self.paper[None, :] * (1.0 - wgt[:, None])
                         + ink[None, :] * wgt[:, None], 0, 255).astype(np.uint8)
            self.gray_lut[n] = gl
            self.tinted_flat[n] = gl[al].reshape(-1, self.tile_h * n, self.tile_w * n, 3)
        self.atlas_build_ms = (time.perf_counter() - t0) * 1000.0
        if verbose:
            print(f"[card] sizes={sizes} weights={self.weights} ink={list(self.ink)} "
                  f"tracking={ {n: self.tracking.get(n, 0.96) for n in sizes} } "
                  f"build={self.atlas_build_ms:.0f}ms")
        # action detection (head shake / nod) -> phrase inside that silhouette
        from action import ActionTracker
        self.actions = ActionTracker(cfg)
        self._act_inst = -1
        self._prev_act_inst = -1
        self._act_glyphs = None
        self._act_kind = None

        # --- phrase atoms -----------------------------------------------------
        # When someone is shaking their head the phrase must be the unit that
        # scales -- blowing up a single 人 while the small cells spell out
        # 人在摇头 makes the two layers disagree.  So each block size gets a
        # pre-rendered tile holding the WHOLE phrase in a 2x2 arrangement, each
        # character drawn at the largest size that fits its sub-box.  Rendering
        # it once at startup keeps the runtime path a single array index.
        # One atom set PER ACTION -- building only the shake phrase meant a nod
        # drew the shake words, because the block path picked whichever text the
        # detector happened to report.
        self.atom: Dict[str, Dict[int, np.ndarray]] = {}
        if self.actions.enabled and han:
            from PIL import Image, ImageDraw, ImageFont
            for kind, spec in self.actions.kinds.items():
                txt = spec["text"]
                if len(txt) != 4:
                    continue
                side = int(np.ceil(np.sqrt(len(txt))))
                per = {n: {} for n in sizes}
                for n in sizes:
                    TH, TW = self.tile_h * n, self.tile_w * n
                    acc = np.zeros((TH, TW), np.uint8)
                    bh, bw = TH // side, TW // side
                    for i, ch in enumerate(txt):
                        rr, cc = divmod(i, side)
                        y0, x0 = rr * bh, cc * bw
                        best = 1
                        for cand in range(4, max(bh, bw) * 2):
                            f = ImageFont.truetype(han, cand)
                            f.set_variation_by_axes([self.weights[-1]])
                            d0 = ImageDraw.Draw(Image.new("L", (8, 8)))
                            l, t, r, b = d0.textbbox((0, 0), ch, font=f)
                            if (r - l) > bw * 0.96 or (b - t) > bh * 0.96:
                                break
                            best = cand
                        SS = 4
                        f = ImageFont.truetype(han, best * SS)
                        f.set_variation_by_axes([self.weights[-1]])
                        canvas = Image.new("L", (bw * SS, bh * SS), 0)
                        d = ImageDraw.Draw(canvas)
                        l, t, r, b = d.textbbox((0, 0), ch, font=f)
                        d.text(((bw * SS - (r - l)) / 2 - l, (bh * SS - (b - t)) / 2 - t),
                               ch, font=f, fill=255)
                        small = np.asarray(canvas.resize((bw, bh), Image.LANCZOS), np.uint8)
                        acc[y0:y0 + bh, x0:x0 + bw] = np.maximum(
                            acc[y0:y0 + bh, x0:x0 + bw], small)
                    per[n] = acc
                self.atom[kind] = per
            if verbose and self.atom:
                print(f"[card] phrase atoms {list(self.atom)} for sizes {sizes}")

        self.n_lev = self.n_w
        # GlyphAtlas.n_glyphs is the CHARSET size (tiles = n_levels * n_glyphs),
        # so this must NOT be divided by the weight count.
        self.n_glyphs = self.atlas[1].n_glyphs
        self._ri = {n: np.arange(self.tile_h * n, dtype=np.int32)[None, :, None]
                    for n in sizes}
        self._ci = {n: np.arange(self.tile_w * n, dtype=np.int32)[None, None, :]
                    for n in sizes}

        # per-cell transition state, all vectorised over the grid
        self.st_q = np.zeros((self.rows, self.cols), np.int16)
        self.st_show = np.full((self.rows, self.cols), -1, np.int16)
        self.st_from = np.full((self.rows, self.cols), -1, np.int16)
        self.st_lev = np.zeros((self.rows, self.cols), np.int8)
        self.st_t = np.ones((self.rows, self.cols), np.float32)
        self.st_hold = np.zeros((self.rows, self.cols), np.int16)

        # Enter high, leave low.  A single threshold makes every boundary cell
        # flicker as the mask breathes, and each flicker is a transition.
        self.obj_thr = float(c.get("object_coverage", 0.28))
        self.cov_ema = float(c.get("mask_ema", 0.6))
        self.obj_exit = float(c.get("object_exit", max(0.05, self.obj_thr - 0.12)))
        self._obj_prev = None
        self._cov = None
        # luma smoothing with a dead-band; without it the quantised word index
        # flip-flops every frame for any cell sitting near the split
        self.norm_ema = float(c.get("norm_ema", 0.5))
        self.norm_dead = float(c.get("norm_deadband", 0.09))
        self.glyph_hyst = float(c.get("glyph_hysteresis", 0.22))
        self._nsm = None

        an = dict(c.get("rise", {}))
        self.an_on = bool(an.get("enabled", True))
        self.xf_frames = max(1, int(an.get("frames", 14)))
        # Re-planning the headline layout every frame makes blocks flicker in and
        # out as the luma wobbles, and every change flips a whole region of cells
        # between "inside a block" and "free cell" at once -- a mass transition
        # that washes out a band of the picture.  Hold the layout for a while.
        self.layout_every = max(1, int(c.get("layout_every", 20)))
        self._layout = None
        self._btrans: Dict[tuple, list] = {}
        self.travel = float(an.get("travel", 0.0))
        self.fade_gamma = float(an.get("fade_gamma", 0.62))
        # alpha ramps only over this fraction of the roll, so most of the travel
        # happens at full opacity
        self.fade_frac = float(an.get("fade_frac", 0.30))
        self._trans: Dict[tuple, list] = {}

        self.cats = cs.category_list()
        self.cat_slot = {c: i for i, c in enumerate(self.cats)}
        self.cat_words = [cs.cat_words[c] for c in self.cats]
        # (n_cats, max_words) glyph-index table so picking a word is a gather
        width = max(len(w) for w in self.cat_words)
        self.word_tab = np.stack([
            np.pad(w, (0, width - len(w)), mode="edge") for w in self.cat_words]).astype(np.int16)
        self.nw_lut = np.array([len(w) for w in self.cat_words], np.float32)

        # --- luma bands -------------------------------------------------------
        # Bright -> dark.  Each band owns a glyph pool; the darker the band, the
        # "more people" the character carries (人 / 从 / 众 / 𠈌).
        tb = cfg.get("typeset", {})
        lb = tb.get("luma_bands", {}) or {}
        # digitize() wants ascending edges and returns 0 for the DARKEST bin,
        # but the config lists bands bright -> dark.  So we flip the index to
        # keep band 0 == brightest; otherwise the whole table applies backwards.
        self.band_edges = np.sort(np.array(
            [float(v) for v in lb.get("edges", [0.8, 0.6, 0.4, 0.2])], np.float32))
        bands = lb.get("bands", []) or []
        self.band_words = []
        for bnd in bands:
            self.band_words.append(np.array([cs.index(w) for w in bnd.get("words", ["人"])],
                                            np.int16))
        self.n_bands = len(self.band_words)
        # 1:1 within a band, and stable in time: a fixed per-cell roll
        rngb = np.random.default_rng(int(c.get("band_seed", 7717)))
        self.band_roll = rngb.random((self.rows, self.cols)).astype(np.float32)
        self.hold_frames = int(c.get("glyph_hold", 12))
        # Only the silhouette may re-roll its characters.  Cells well inside the
        # mask are frozen the moment they become interior, so the figure's body
        # stays put while its outline is what moves.
        self.edge_only = bool(c.get("edge_only", False))
        self.edge_width = max(1, int(c.get("edge_width", 1)))
        self._k3 = np.ones((3, 3), np.uint8)
        # how often a headline re-rolls through its word bank; 0 disables
        self.reroll = int(c.get("big_reroll", 36))
        # Which word a merged headline may use.  0 = always the first (人), which
        # keeps the denser word (众) exclusive to the smallest size; -1 restores
        # the luma-driven choice across the whole bank.
        self.big_word_index = int(c.get("big_word_index", 0))

    # ------------------------------------------------------------------
    def _norm(self, frame_bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame_bgr, (self.work_w, self.work_h),
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.tonemap == "clahe":
            gray = self._clahe.apply(gray)
        norm = cv2.resize(gray, (self.cols, self.rows),
                          interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if self._nsm is None:
            self._nsm = norm
        else:
            d = norm - self._nsm
            self._nsm = np.where(np.abs(d) > self.norm_dead,
                                 self._nsm + self.norm_ema * d, self._nsm)
        return self._nsm

    def _mask(self, det: Detection | None) -> Tuple[np.ndarray, np.ndarray]:
        if det is None or not det.cat_cov:
            if self._cov is not None:
                self._cov *= (1.0 - self.cov_ema)
            peak = self._cov.max(axis=0) if self._cov is not None else \
                np.zeros((self.rows, self.cols), np.float32)
            if self._obj_prev is None:
                m = peak > self.obj_thr
            else:
                m = np.where(self._obj_prev, peak > self.obj_exit, peak > self.obj_thr)
            self._obj_prev = m
            return m, np.zeros((self.rows, self.cols), np.int32)
        stack = np.zeros((len(self.cats), self.rows, self.cols), np.float32)
        for cat, cov in det.cat_cov.items():
            slot = self.cat_slot.get(cat)
            if slot is not None:
                stack[slot] = cov
        self._cov = stack if self._cov is None else \
            self._cov * (1.0 - self.cov_ema) + stack * self.cov_ema
        peak = self._cov.max(axis=0)
        if self._obj_prev is None:
            m = peak > self.obj_thr
        else:
            m = np.where(self._obj_prev, peak > self.obj_exit, peak > self.obj_thr)
        self._obj_prev = m
        return m, self._cov.argmax(axis=0).astype(np.int32)

    # ------------------------------------------------------------------
    def render(self, frame_bgr: np.ndarray, det: Detection | None = None,
               index: int = 0) -> np.ndarray:
        norm = self._norm(frame_bgr)
        obj, cat_slot = self._mask(det)
        if self.actions.enabled:
            g = cv2.cvtColor(cv2.resize(frame_bgr, (self.work_w, self.work_h),
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            self.actions.update(det, g, fresh=(det is not None and det.age == 0))
        self._act_inst = -1
        self._act_glyphs = self._act_kind = None
        if self.actions.enabled and det is not None and det.inst_map is not None:
            # Prefer whoever was acting last.  Iterating the dict and taking the
            # first hit makes the phrase hop between two people as their states
            # flicker independently (measured: the acting instance changed 4 times
            # in 150 frames of a clip where BOTH people move identically).
            order = sorted(self.actions.state,
                           key=lambda k: (k != self._prev_act_inst, k))
            for k in order:
                st = self.actions.state[k]
                if st == ActionTracker.STILL:
                    continue
                g = self.actions.text_glyphs(self.cs, k)
                if g is not None and g.size:
                    self._act_inst, self._act_glyphs, self._act_kind = k, g, st
                    break
        self._prev_act_inst = self._act_inst
        canvas = np.empty((self.out_h, self.out_w, 3), np.uint8)
        canvas[:] = self.paper

        # --- headline layout (held for `layout_every` frames) ------------------
        claimed = np.zeros((self.rows, self.cols), bool)
        blocks = []
        if self.typeset.enabled:
            if self._layout is None or index % self.layout_every == 0:
                self._layout = self.typeset.plan(
                    norm, obj, cat_slot, len(self.cats),
                    det.inst_map if det is not None else None,
                    prev=self._layout)[0]
            for b in self._layout:
                if obj[b.r:b.r + b.n, b.c:b.c + b.n].mean() > 0.5:
                    blocks.append(b)
                    claimed[b.r:b.r + b.n, b.c:b.c + b.n] = True

        # --- whitespace as hierarchy ------------------------------------------
        # The largest headline is the frame's single entry point, so it also gets
        # its second hierarchy vector: a ring of empty cells around it.  Space is
        # a full hierarchy lever -- an isolated element reads as display level
        # regardless of its size.
        # Every largest-size block gets the ring, not just one: with headlines
        # distributed per person, singling out one of them would make the other
        # person's headline look like an accident.
        ring = None
        if self.hero_margin > 0 and blocks:
            top = max(b.n for b in blocks)
            heroes = [b for b in blocks if b.n == top]
            ring = np.zeros((self.rows, self.cols), bool)
            for hero in heroes:
                r0 = max(0, hero.r - self.hero_margin)
                r1 = min(self.rows, hero.r + hero.n + self.hero_margin)
                c0 = max(0, hero.c - self.hero_margin)
                c1 = min(self.cols, hero.c + hero.n + self.hero_margin)
                ring[r0:r1, c0:c1] = True
                ring[hero.r:hero.r + hero.n, hero.c:hero.c + hero.n] = False
        self._hero = max(blocks, key=lambda b: b.n) if blocks else None

        # --- per-cell state, vectorised ---------------------------------------
        # Hysteresis on the quantised luma plus a refractory hold: a cell cannot
        # re-pick its glyph while `st_hold` is counting down.  Between them the
        # number of glyph changes per frame collapses, which is both the visual
        # fix (the picture stops shimmering) and the performance fix (far fewer
        # transitions to draw).
        step = 1.0 / self.xf_frames
        on = obj & ~claimed
        if ring is not None:
            on = on & ~ring
        # glyph comes from the luma BAND, not from a per-category bank: every cell
        # of a given brightness draws from the same small pool, at equal share
        band = ((max(0, self.n_bands - 1) - np.digitize(norm, self.band_edges))
                .astype(np.int16))
        band = np.clip(band, 0, max(0, self.n_bands - 1))
        pick = (self.band_roll * max(1, max((a.size for a in self.band_words), default=1))
                ).astype(np.int16)                                # stable, uniform
        wmax = max((a.size for a in self.band_words), default=1)
        wtab = np.zeros((max(1, self.n_bands), wmax), np.int16)
        for bi, arr in enumerate(self.band_words):
            wtab[bi, :arr.size] = arr
            wtab[bi, arr.size:] = arr[-1]
        glyph_new = wtab[band, pick % wmax]
        # Inside a person who is shaking their head, the silhouette repeats the
        # phrase itself instead of single characters.  The pattern is a fixed
        # function of (row, col) so it is rock stable frame to frame.
        if self._act_glyphs is not None and det is not None and det.inst_map is not None:
            m = (det.inst_map == self._act_inst) & on
            if m.any():
                rr2, cc2 = np.nonzero(m)
                pat = ((rr2 * 3 + cc2 * 5) % self._act_glyphs.size).astype(np.int16)
                glyph_new = glyph_new.copy()
                glyph_new[rr2, cc2] = self._act_glyphs[pat]
        # ---- weight carries the tone ----
        if self.n_w > 1:
            we = self.weight_edges if self.weight_edges is not None else \
                np.linspace(0.0, 1.0, self.n_w + 1)[1:-1]
            widx = np.clip(np.digitize(norm, we), 0, self.n_w - 1).astype(np.int16)
            if self.weight_reverse:
                widx = (self.n_w - 1) - widx
        else:
            widx = np.zeros_like(self.st_lev, np.int16)
        nw = np.ones_like(norm)
        lev_new = np.clip((norm * self.n_lev).astype(np.int8), 0, self.n_lev - 1)

        if self.edge_only:
            u8 = obj.astype(np.uint8)
            core = cv2.erode(u8, self._k3)
            edge = obj & (core == 0)
            if self.edge_width > 1:
                k = np.ones((2 * self.edge_width - 1,) * 2, np.uint8)
                edge = obj & (cv2.dilate(edge.astype(np.uint8), k) > 0)
            movable = edge
        else:
            movable = on

        # An acting person overrides the edge gate: the phrase has to appear
        # across the whole silhouette, but edge_only would keep every interior
        # cell frozen on its old glyph and the phrase would only ever show up as
        # a few characters on the rim.
        if self._act_glyphs is not None and det is not None and det.inst_map is not None:
            movable = movable | (det.inst_map == self._act_inst)

        new_ink = on & (self.st_show < 0)
        changed = (on & (self.st_show >= 0) & (glyph_new != self.st_show)
                   & (self.st_hold <= 0) & movable)
        self.st_from = np.where(changed, self.st_show, self.st_from)
        self.st_show = np.where(new_ink | changed, glyph_new, self.st_show)
        self.st_lev = np.where(new_ink | changed, widx, self.st_lev)
        self.st_t = np.where(new_ink, 1.0,
                             np.where(changed, 0.0, np.minimum(1.0, self.st_t + step)))
        self.st_hold = np.where(changed, self.hold_frames,
                                np.maximum(self.st_hold - 1, 0))
        lost = ~on & (self.st_show >= 0)
        self.st_show = np.where(lost, -1, self.st_show)
        self.st_t = np.where(lost, 1.0, self.st_t)

        # --- settled cells: one vectorised scatter ----------------------------
        settled = on & (self.st_t >= 1.0)
        rr, cc = np.nonzero(settled)
        if rr.size:
            flat = (self.st_lev[rr, cc].astype(np.int32) * self.n_glyphs
                    + self.st_show[rr, cc].astype(np.int32))
            tiles = self.tinted_flat[1][flat]                    # (k, th, tw, 3)
            ri = rr.astype(np.int32)[:, None, None] * self.tile_h + self._ri[1]
            ci = cc.astype(np.int32)[:, None, None] * self.tile_w + self._ci[1]
            canvas[ri, ci] = tiles

        # --- cells mid-transition: few, so a small loop is fine ---------------
        mid = on & (self.st_t < 1.0)
        mr, mc = np.nonzero(mid)
        if mr.size:
            rise = self.travel * self.tile_h
            for k in range(mr.size):
                y0 = int(mr[k]) * self.tile_h
                x0 = int(mc[k]) * self.tile_w
                clip = (y0, y0 + self.tile_h)
                t = float(self.st_t[mr[k], mc[k]])
                a1 = self.alpha[1]
                self._blit(canvas, a1[int(self.st_show[mr[k], mc[k]])],
                           y0, x0, t, rise * (1.0 - t), clip, 1)
                fg = int(self.st_from[mr[k], mc[k]])
                if fg >= 0:
                    self._blit(canvas, a1[fg], y0, x0, 1.0 - t, -rise * t, clip, 1)

        # --- headline blocks --------------------------------------------------
        # state = [cur_glyph, from_glyph, t, leaving, age, q]
        present = set()
        for b in blocks:
            key = (b.r, b.c, b.n)
            present.add(key)
            words = self.cat_words[b.cat] if 0 <= b.cat < len(self.cat_words) \
                else self.cat_words[0]
            nwb = len(words)
            if self.big_word_index >= 0:
                q = min(self.big_word_index, nwb - 1)
            else:
                q = max(0, min(nwb - 1, int(b.mean * nwb)))
            gi = int(words[q])
            st = self._btrans.get(key)
            if st is None or st[3]:
                # position-derived phase offset: synchronised re-rolls read as a
                # mechanical counter, staggered ones as life
                seed_age = (b.r * 7 + b.c * 13 + b.n * 5) % max(1, self.reroll or 1)
                bw = (min(self.n_w - 1, int(b.mean * self.n_w)) if self.n_w > 1 else 0)
                if self.weight_reverse and self.n_w > 1:
                    bw = (self.n_w - 1) - bw
                self._btrans[key] = [gi, gi, 0.0, False, seed_age, q, bw]
            else:
                st[4] += 1
                bw = (min(self.n_w - 1, int(b.mean * self.n_w)) if self.n_w > 1 else 0)
                if self.weight_reverse and self.n_w > 1:
                    bw = (self.n_w - 1) - bw
                st[6] = bw
                if gi != st[0]:
                    self._btrans[key] = [gi, st[0], 0.0, False, 0, q, bw]
                elif (self.reroll > 0 and st[4] >= self.reroll
                      and self.big_word_index < 0 and nwb > 1):
                    q2 = (st[5] + 1) % nwb
                    self._btrans[key] = [int(words[q2]), st[0], 0.0, False, 0, q2, st[6]]
                else:
                    st[2] = min(1.0, st[2] + step)
        for key, st in list(self._btrans.items()):
            if key in present:
                continue
            if not st[3]:
                st[1], st[3], st[2] = st[0], True, 0.0
            else:
                st[2] = min(1.0, st[2] + step)
                if st[2] >= 1.0:
                    self._btrans.pop(key)

        for (r, c, n), st in self._btrans.items():
            ba = self.alpha[n]
            atom = None
            per = self.atom.get(self._act_kind) if self.atom else None
            if per and self._act_glyphs is not None and det is not None \
                    and det.inst_map is not None and n in per:
                patch = det.inst_map[r:r + n, c:c + n]
                if patch.size and int(patch.max()) == self._act_inst:
                    atom = per[n]
            y0, x0 = r * self.tile_h, c * self.tile_w
            t = st[2]
            rise = self.travel * self.tile_h * n
            a_in = t ** self.fade_gamma
            a_out = (1.0 - t) ** self.fade_gamma
            base = st[6] * self.n_glyphs
            if atom is not None:
                # one atomic phrase, scaled to this block; no cross-fade, the
                # phrase simply is or is not there
                if not st[3] or t < 1.0:
                    self._blit(canvas, atom, y0, x0, a_in if not st[3] else a_out,
                               rise * (1.0 - t) if not st[3] else -rise * t, None, n)
                continue
            if st[3]:
                self._blit(canvas, ba[base + st[1]], y0, x0, a_out, -rise * t, None, n)
            elif t >= 1.0:
                self._blit(canvas, ba[base + st[0]], y0, x0, 1.0, 0.0, None, n)
            else:
                self._blit(canvas, ba[base + st[0]], y0, x0, a_in, rise * (1.0 - t), None, n)
                self._blit(canvas, ba[base + st[1]], y0, x0, a_out, -rise * t, None, n)

        if self.hud:
            self._draw_hud(canvas, det, index)
        return canvas

    # ------------------------------------------------------------------
    def _blit(self, canvas, tile, y0, x0, alpha, dy, clip=None, size=1) -> None:
        """Alpha-blend one glyph tile at a vertical offset.

        `alpha` comes from the transition, `dy` from the roll.  `clip` restricts
        the draw to a vertical band (the unit's own rect) so a rolling glyph
        cannot spill into the cell above it.  Blending through a 256-entry ladder
        keeps this to two numpy ops per tile.
        """
        if alpha <= 0.004:
            return
        th, tw = tile.shape
        ys = int(round(y0 + dy))
        sy0 = max(0, -ys)
        sy1 = th - max(0, ys + th - self.out_h)
        if clip is not None:
            cy0, cy1 = clip
            sy0 = max(sy0, cy0 - ys)
            sy1 = min(sy1, cy1 - ys)
        if sy1 <= sy0:
            return
        w8 = (tile[sy0:sy1].astype(np.uint16) * int(alpha * 255.0)) >> 8
        if not w8.any():
            return
        cy = max(0, ys)
        region = canvas[cy:cy + (sy1 - sy0), x0:x0 + tw]
        # DARKEN-ONLY compositing.  A plain assignment writes the *paper* colour
        # wherever the glyph has no ink, so every moving cell dragged an opaque
        # white box around with it and wiped whatever it overlapped -- which is
        # why the animation looked like "the character plus its white border"
        # fading.  Taking the darker of (canvas, tile) leaves non-ink pixels
        # untouched, so only the strokes themselves fade.
        np.minimum(region, self.gray_lut[size][w8], out=region)

    def _draw_hud(self, frame: np.ndarray, det: Detection | None, index: int) -> None:
        s = self.scale
        ink = tuple(int(v) for v in self.ink)
        dim = tuple(int(v) for v in (self.ink.astype(np.int32) * 0.45
                                     + self.paper.astype(np.int32) * 0.55))
        pad, y = 12 * s, 20 * s
        txt = "TEXTVISION"
        if self.hud_label:
            txt += "  /  " + self.hud_label
        cv2.putText(frame, txt, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * s, ink, 1, cv2.LINE_AA)
        if det is not None and det.counts:
            items = sorted(det.counts.items(), key=lambda kv: -kv[1])[:4]
            t2 = "   ".join(f"{c.upper()} {n}" for c, n in items)
            (tw, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, 0.42 * s, 1)
            cv2.putText(frame, t2, (self.out_w - pad - tw, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42 * s, ink, 1, cv2.LINE_AA)
        cv2.line(frame, (pad, y + 9 * s), (self.out_w - pad, y + 9 * s), dim, 1, cv2.LINE_AA)

    @property
    def grid(self) -> str:
        return (f"{self.cols}x{self.rows} cells @ {self.tile_w}x{self.tile_h}px "
                f"-> {self.out_w}x{self.out_h}  [card: ink on paper, objects only]")
