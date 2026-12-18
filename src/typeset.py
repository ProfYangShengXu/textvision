"""Typesetting engine -- the final-output layout pass.

The renderer produces a *uniform* grid: every cell is one glyph at one size.
That is what makes the output read as "a character grid" rather than as
typography.  A real page has **scale contrast** -- a few huge words against fine
body text.  This pass re-lays-out the finished grid: 2x2 / 3x3 / 4x4 blocks of
cells merge into a single glyph rendered at N x the cell size, and those cells
are blanked in the base composite so the big glyph *replaces* them.

Three properties matter more than the merging itself:

* **Tone survives.**  Ink density is scale-invariant, so a big '%' still reads
  bright and a big '.' still reads dark; the block's mean luma picks the glyph
  exactly as it does per cell.  Big type does not distort the image.
* **Colour comes from the cells it replaces** -- the block's foreground is the
  mean of the per-cell colours underneath, so grading, duotone and the vignette
  stay consistent across the seam.
* **The layout must not boil.**  Randomness is a *fixed-seed field over cells*,
  never a per-frame draw, and the accept test reads the temporally smoothed luma.
  A static scene therefore keeps a static layout; real motion still re-flows it.

Coherence gates keep the big type where it belongs: a block merges only if its
cells are tonally similar and it does not straddle an object/background edge.
Smooth walls become giant characters; faces and busy edges keep fine type.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from charset import CharSet
from render import GlyphAtlas, parse_levels


@dataclass
class Block:
    r: int          # cell row of the top-left corner
    c: int
    n: int          # 2, 3 or 4
    mean: float     # mean of the temporally smoothed luma over the block
    cat: int        # dominant category slot, or -1 for background


def _integral(a: np.ndarray) -> np.ndarray:
    return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _rect_sum(i: np.ndarray, n: int) -> np.ndarray:
    """Windowed sum over every n x n block -> shape (rows-n+1, cols-n+1)."""
    return i[n:, n:] - i[:-n, n:] - i[n:, :-n] + i[:-n, :-n]


class Typesetter:
    """Plans merged blocks and paints them onto the composed frame."""

    def __init__(self, cs: CharSet, cfg: dict, font_paths: Dict[str, str],
                 tile_w: int, tile_h: int, cache_dir: str | None = None,
                 verbose: bool = True, with_atlases: bool = True):
        t = dict(cfg.get("typeset", {}))
        t.update(cs.style.get("typeset", {}))     # per-style override wins
        self.enabled = bool(t.get("enabled", True))
        self.p = float(t.get("merge_prob", 0.8))
        self.sizes: List[int] = [int(v) for v in t.get("block_sizes", [4, 3, 2])]
        w = np.array(t.get("size_weights") or [1.0] * len(self.sizes), dtype=np.float64)
        self.weights = w / w.sum()
        self.coherence_std = float(t.get("coherence_std", 30.0))
        self.purity = float(t.get("object_purity", 0.85))
        self.max_cover = float(t.get("max_cover", 0.55))
        self.min_gap = int(t.get("min_gap", 0))
        # Growth: a cell that touches an existing headline is far more likely to
        # become one itself, so blocks cluster into typographic masses instead of
        # scattering as isolated marks.  Implemented as a spatial multiplier on
        # the merge roll, which needs min_gap == 0 to be visible at all.
        self.neighbor_boost = float(t.get("neighbor_boost", 3.0))
        # Sizes at or above this are not left to chance: if a region is coherent
        # enough to host one, it gets one.  These are placed in a first pass, so
        # they claim their cells before the smaller (probabilistic) blocks do.
        self.guaranteed_from = int(t.get("guaranteed_from", 10 ** 6))
        # A separate, small budget for the guaranteed sizes.  Without it they are
        # placed first (they have to be, or the small blocks fragment the region
        # out from under them) and then eat every cell, so 2x2..5x5 never appear.
        self.guaranteed_cover = float(t.get("guaranteed_cover", 1.0))
        # At most one headline per block size in the whole frame: a 6x6, a 5x5,
        # a 4x4... each may appear once.  Turns the layout into a deliberate,
        # countable set of accents instead of a density-driven fill.
        self.one_per_size = bool(t.get("one_per_size", False))
        # "silhouette" = tile the mask largest-first so the union of the glyph
        # boxes approximates the silhouette (big glyphs inside, small at the rim).
        # "coherence" = the original probabilistic planner.
        self.fit_mode = str(t.get("fit_mode", "coherence"))
        self.fit_min_cover = float(t.get("fit_min_cover", 0.995))
        # Upgrade difficulty rises as the region gets darker: bright areas merge
        # readily, dark areas stay fine-grained.
        # Five luma bands, bright -> dark.  Each band says whether a cell in it
        # may upgrade into a headline, how likely, and how big it may get.
        lb = t.get("luma_bands", {}) or {}
        # ascending, and band 0 == brightest (the config lists them bright -> dark)
        self.band_edges = np.sort(np.array(
            [float(v) for v in lb.get("edges", [])], np.float32))
        self.band_prob = np.array([float(b.get("prob", 0.0)) for b in lb.get("bands", [])],
                                  np.float32)
        self.band_max = np.array([int(b.get("max_size", 1)) for b in lb.get("bands", [])],
                                 np.int32)
        self.use_bands = self.band_prob.size > 0 and self.band_edges.size > 0
        self.neighbor_radius = int(t.get("neighbor_radius", 1))
        # Headlines need air, and the subject deserves the biggest type: cap the
        # background at a smaller block size than the objects by default.
        self.max_size_bg = int(t.get("max_size_bg", 3))
        self.max_size_object = int(t.get("max_size_object", 4))
        # Large background glyphs get their own ramp by default: a giant '+' or
        # '=' reads as a geometric shape, a giant 'H' or 'M' reads as *type*.
        self.big_ramp = cs.ramps.get(t.get("big_ramp", "")) if t.get("big_ramp") else None
        # Ink density is scale-invariant, so a merged block needs no tonal
        # compensation -- it inherits the exact colour of the cells it replaces.
        # This knob exists only as a taste override.
        self.bg_block_gain = float(t.get("bg_block_gain", 0.88))
        self.seed = int(t.get("seed", 20250913))
        # Which word a merged headline may use: 0 = always the first, so the
        # denser words stay exclusive to the smallest size.  -1 = luma-driven.
        self.big_word_index = int(t.get("big_word_index", 0))
        self.level_boost = int(t.get("level_boost", 1))
        self.prefer_object = bool(t.get("prefer_object", True))
        self.cs = cs
        self.n_glyphs = len(cs)
        self.levels = parse_levels(cs.style.get("glyph_levels", [1.0]))
        self.n_lev = len(self.levels)
        self.atlases: Dict[int, GlyphAtlas] = {}
        self.build_ms = 0.0
        if self.enabled and with_atlases:
            import time
            t0 = time.perf_counter()
            for n in self.sizes:
                self.atlases[n] = GlyphAtlas(cs, font_paths, tile_w * n, tile_h * n,
                                             self.levels, cache_dir=cache_dir, verbose=False)
            self.build_ms = (time.perf_counter() - t0) * 1000.0
            if verbose:
                print(f"[typeset] blocks={self.sizes} p={self.p} "
                      f"std<{self.coherence_std} cover<={self.max_cover:.0%} "
                      f"atlas={ {n: tuple(a.alpha.shape) for n, a in self.atlases.items()} } "
                      f"build={self.build_ms:.0f}ms")

    # -- layout ----------------------------------------------------------
    def prepare(self, rows: int, cols: int) -> None:
        """Fixed per-cell random fields + a deterministic, non-raster scan order."""
        rng = np.random.default_rng(self.seed)
        self.merge_roll = rng.random((rows, cols))
        self.size_idx = np.searchsorted(np.cumsum(self.weights), rng.random((rows, cols)),
                                        side="right").clip(0, len(self.sizes) - 1)
        order = np.arange(rows * cols)
        rng.shuffle(order)
        self.scan = [(int(i // cols), int(i % cols)) for i in order]
        # inverse permutation: lets the planner visit only surviving candidates
        # while keeping the exact same scan order (order decides which block wins)
        self.rank = np.empty(rows * cols, np.int32)
        self.rank[order] = np.arange(rows * cols, dtype=np.int32)
        self.rank = self.rank.reshape(rows, cols)
        self.rows, self.cols = rows, cols

    def plan_fit(self, obj_mask: np.ndarray, cat_slot: np.ndarray,
                 inst_map: np.ndarray | None = None, budget: float = 1.0,
                 prev: List[Block] | None = None
                 ) -> Tuple[List[Block], np.ndarray]:
        """Largest-first tiling of the silhouette.

        One summed-area table over `~mask | claimed` answers both questions at
        once: a rect is placeable iff its sum is exactly 0.  That is the
        word_cloud trick, and it is what keeps this cheap -- the alternative
        (test the mask, then test overlap with an n x n slice) is O(n^2) per
        candidate in Python instead of O(1) in numpy.

        Do NOT port amueller/word_cloud's query_integral_image: it walks every
        valid corner twice (count, then pick), discarding the O(1) the table
        allows.

        Greedy largest-square tiling carries NO approximation guarantee -- a
        13x11 rect has optimum 6 squares where greedy yields 8 (~1.3x).  That is
        visually irrelevant for a silhouette, so greedy is the right call.
        """
        if not self.enabled or not hasattr(self, "rows"):
            return [], np.zeros((0, 0), dtype=bool)
        # Fill holes first: a rectilinear region WITH holes is the NP-hard case
        # for square tiling, and a filled gap lets a bigger glyph span what used
        # to be the space between an arm and the torso.
        m8 = obj_mask.astype(np.uint8)
        ff = m8.copy()
        cv2.floodFill(ff, np.zeros((self.rows + 2, self.cols + 2), np.uint8), (0, 0), 1)
        obj_mask = (m8 | (1 - ff)).astype(bool)

        occ = np.zeros((self.rows, self.cols), dtype=bool)
        cap = int(budget * self.rows * self.cols)
        used = 0
        used_sizes: Dict[int, set] = {}
        out: List[Block] = []

        def sat():
            return _integral(((~obj_mask) | occ).astype(np.float32))

        def place(b, n, cover):
            nonlocal used
            out.append(b)
            occ[b.r:b.r + n, b.c:b.c + n] = True
            used += n * n
            used_sizes.setdefault(-1, set()).add(n)

        # --- layout persistence -------------------------------------------------
        # Re-planning from scratch every layout_every frames lets a block flip
        # 2x2 <-> 3x3 as the mask edge wobbles.  Secord (NPAR 2002) sec4.2
        # documents exactly this: regions joined at different QUANTISED density
        # levels give seams that "cannot merge smoothly" and shimmer in
        # animation.  So seed with the previous blocks that are still legal.
        if prev:
            I = sat()
            for b in sorted(prev, key=lambda x: -x.n):
                n = b.n
                if n not in self.sizes or b.r + n > self.rows or b.c + n > self.cols:
                    continue
                if _rect_sum(I, n)[b.r, b.c] > 0.5:
                    continue
                out.append(b)
                occ[b.r:b.r + n, b.c:b.c + n] = True
                used += n * n
                used_sizes.setdefault(-1, set()).add(n)
                I = sat()

        for n in sorted(self.sizes, reverse=True):
            if n > min(self.rows, self.cols):
                continue
            I = sat()
            free = _rect_sum(I, n) == 0
            ri, ci = np.nonzero(free)
            if ri.size == 0:
                continue
            seq = np.argsort(self.rank[ri, ci], kind="stable")
            for k in seq:
                if used + n * n > cap:
                    break
                r, c = int(ri[k]), int(ci[k])
                if occ[r:r + n, c:c + n].any():
                    continue                       # claimed by an earlier stamp
                inst = -1
                if inst_map is not None:
                    patch = inst_map[r:r + n, c:c + n]
                    vals, cnts = np.unique(patch[patch >= 0], return_counts=True)
                    inst = int(vals[cnts.argmax()]) if vals.size else -1
                if self.one_per_size and n in used_sizes.get(inst, ()):
                    continue
                cat = -1
                cm = np.asarray(cat_slot[r:r + n, c:c + n])
                vals, cnts = np.unique(cm[cm >= 0], return_counts=True)
                if vals.size:
                    cat = int(vals[cnts.argmax()])
                cover = 1.0 - float(_rect_sum(I, n)[r, c]) / float(n * n)
                out.append(Block(r, c, n, cover, cat))
                occ[r:r + n, c:c + n] = True
                used += n * n
                used_sizes.setdefault(inst, set()).add(n)
        return out, occ

    def plan(self, norm: np.ndarray, obj_mask: np.ndarray, cat_slot: np.ndarray,
             n_cats: int, inst_map: np.ndarray | None = None,
             prev: List[Block] | None = None
             ) -> Tuple[List[Block], np.ndarray]:
        """Greedy, coherence-gated packing -> (blocks, claimed_cells)."""
        if not self.enabled or not hasattr(self, "rows"):
            return [], np.zeros((0, 0), dtype=bool)      # never prepared
        if self.fit_mode == "silhouette":
            return self.plan_fit(obj_mask, cat_slot, inst_map, prev=prev)
        claimed = np.zeros((self.rows, self.cols), dtype=bool)
        if self.p <= 0.0:
            return [], claimed

        I1 = _integral(norm)
        I2 = _integral(norm * norm)
        IO = _integral(obj_mask.astype(np.float32))
        IC = [_integral(((cat_slot == k) & obj_mask).astype(np.float32)) for k in range(n_cats)]

        stats = {}
        for n in self.sizes:
            if n > min(self.rows, self.cols):
                continue
            area = float(n * n)
            m = _rect_sum(I1, n) / area
            var = np.maximum(_rect_sum(I2, n) / area - m * m, 0.0)
            stats[n] = (m, np.sqrt(var), _rect_sum(IO, n) / area,
                        np.stack([_rect_sum(ic, n) / area for ic in IC]) if n_cats else None)

        budget = int(self.max_cover * self.rows * self.cols)
        g_budget = int(self.guaranteed_cover * self.rows * self.cols)
        g_used = 0
        used = 0
        # one block per size, per INSTANCE when an instance map is supplied --
        # so two people each get their own 7x7 / 5x5 / 3x3 / 2x2 instead of one
        # person hoarding all of them
        used_sizes: Dict[int, set] = {}
        blocks: List[Block] = []
        lo, hi = 1.0 - self.purity, self.purity
        g = self.min_gap

        # Vectorised pre-filter: every test that does not depend on which cells
        # earlier blocks claimed is decided here, so the greedy loop below only
        # touches survivors (keeps the 2400-iteration Python loop cheap).
        cand = np.zeros((self.rows, self.cols), np.int8)
        for si, n in enumerate(self.sizes):
            st = stats.get(n)
            if st is None:
                continue
            mean, std, objf, _catf = st
            h, w = mean.shape
            # pre-filter with the *most permissive* probability; the strict test
            # (including the neighbourhood boost) happens in the greedy loop
            if self.use_bands:
                bnd = np.clip(self.band_prob.size - 1 - np.digitize(mean, self.band_edges),
                              0, self.band_prob.size - 1)
                roll_ok = self.merge_roll[:h, :w] < np.clip(
                    self.band_prob[bnd] * max(1.0, self.neighbor_boost), 0.0, 0.97)
                ok = roll_ok
            else:
                ok = self.merge_roll[:h, :w] < min(0.97, self.p * max(1.0, self.neighbor_boost))
            ok &= std <= self.coherence_std
            of = objf[:h, :w]
            ok &= ~((of > lo) & (of < hi))
            # per-context size cap applied up front: a context capped at 1 simply
            # never produces a block, so the background stays fine-textured
            allowed = np.where(of > 0.5, self.max_size_object, self.max_size_bg)
            ok &= n <= allowed
            ok &= self.size_idx[:h, :w] == si
            cand[:h, :w][ok] = n

        # only survivors enter the greedy loop, still in scan order -- but the
        # guaranteed large sizes go first so a 6x6 gets its cells before a swarm
        # of 2x2s can fragment the region out from under it
        cr, cc = np.nonzero(cand)
        if cr.size:
            seq = np.argsort(self.rank[cr, cc], kind="stable")
            cand_list = [(int(cr[i]), int(cc[i]), int(cand[cr[i], cc[i]])) for i in seq]
            cand_list.sort(key=lambda x: (x[2] < self.guaranteed_from, -x[2]))
        else:
            cand_list = []

        for (r, c, n) in cand_list:
            if claimed[r, c]:
                continue
            if r + n > self.rows or c + n > self.cols:
                continue
            if claimed[r:r + n, c:c + n].any():
                continue
            # neighbourhood test does double duty: with min_gap > 0 it keeps air
            # between headlines, with neighbor_boost > 1 it drives growth
            nb = self.neighbor_radius
            near = claimed[max(0, r - nb):r + n + nb, max(0, c - nb):c + n + nb].any()
            if g > 0 and near:
                continue
            bmean = float(stats[n][0][r, c])
            if self.use_bands:
                bi = int(np.clip(self.band_prob.size - 1 - np.digitize(bmean, self.band_edges),
                                 0, self.band_prob.size - 1))
                if n > self.band_max[bi]:
                    n = int(self.band_max[bi])
                    if n < 2 or n not in stats:
                        continue                  # this band may not upgrade at all
                    if (r + n > self.rows or c + n > self.cols
                            or claimed[r:r + n, c:c + n].any()):
                        continue
                    bmean = float(stats[n][0][r, c])
                    bi = int(np.clip(self.band_prob.size - 1 - np.digitize(bmean, self.band_edges),
                                     0, self.band_prob.size - 1))
                    if n > self.band_max[bi]:
                        continue
                p_eff = min(0.97, self.band_prob[bi]
                            * (self.neighbor_boost if near else 1.0))
            else:
                p_eff = min(0.97, self.p * (self.neighbor_boost if near else 1.0))
            if self.merge_roll[r, c] >= p_eff:
                continue
            mean, std, objf, catf = stats[n]
            of = objf[r, c]
            limit = self.max_size_object if of > 0.5 else self.max_size_bg
            if n > limit:
                n = limit
                if n not in stats:
                    continue                   # this context allows no block
                if (r + n > self.rows or c + n > self.cols
                        or claimed[r:r + n, c:c + n].any()):
                    continue
                mean, std, objf, catf = stats[n]
                of = objf[r, c]
                if std[r, c] > self.coherence_std or lo < of < hi:
                    continue
            inst = -1
            if inst_map is not None:
                patch = inst_map[r:r + n, c:c + n]
                vals, cnts = np.unique(patch[patch >= 0], return_counts=True)
                inst = int(vals[cnts.argmax()]) if vals.size else -1
            if self.one_per_size and n in used_sizes.get(inst, ()):
                continue                       # this size is taken for this person
            if used + n * n > budget:
                continue
            if n >= self.guaranteed_from and g_used + n * n > g_budget:
                continue
            cat = -1
            if of > 0.5 and catf is not None:
                cat = int(np.argmax(catf[:, r, c]))
                if not self.prefer_object:
                    cat = -1
            blocks.append(Block(r, c, n, float(mean[r, c]), cat))
            claimed[r:r + n, c:c + n] = True
            used += n * n
            used_sizes.setdefault(inst, set()).add(n)
            if n >= self.guaranteed_from:
                g_used += n * n
        return blocks, claimed

    # -- painting --------------------------------------------------------
    def paint(self, canvas: np.ndarray, blocks: List[Block], fg: np.ndarray,
              ramp: np.ndarray, cat_words: Sequence[np.ndarray], cat_colors: np.ndarray,
              tile_w: int, tile_h: int, darken: float) -> None:
        if not blocks:
            return
        for n in self.sizes:
            group = [b for b in blocks if b.n == n]
            if not group:
                continue
            lut = self.atlases[n].alpha
            tw, th = tile_w * n, tile_h * n

            flat = np.empty(len(group), np.int64)
            cols = np.empty((len(group), 3), np.float32)
            for j, b in enumerate(group):
                if b.cat >= 0:
                    words = cat_words[b.cat]
                    if self.big_word_index >= 0:
                        gi = int(words[min(self.big_word_index, len(words) - 1)])
                    else:
                        gi = int(words[min(len(words) - 1, int(b.mean * len(words)))])
                    col = cat_colors[b.cat].astype(np.float32)
                    v = max(float(col.max()) * (0.80 + 0.40 * b.mean), 175.0)
                    col = np.clip(col * (v / max(float(col.max()), 1.0)), 0, 255)
                else:
                    r_ = self.big_ramp if self.big_ramp is not None else ramp
                    gi = int(r_[min(len(r_) - 1,
                                    int(b.mean * (len(r_) - 1) + 0.5))])
                    # inherit the colour of the cells it replaces
                    col = fg[b.r:b.r + n, b.c:b.c + n].reshape(-1, 3).mean(axis=0)
                    col = col * self.bg_block_gain
                lev = min(self.n_lev - 1, int(b.mean * self.n_lev) + self.level_boost)
                flat[j] = lev * self.n_glyphs + gi
                cols[j] = col

            a = lut[flat]                                          # (k, th, tw) uint8
            bg = cols * darken
            # Integer alpha blend: bg + (fg-bg)*a/255, with >>8 standing in for
            # /255.  MUST be uint16: fg-bg can be ~255 and a is ~255, so the
            # product reaches 65025 and would overflow int16 (that produced
            # negative channels that clipped to 0 -- red text turned green).
            ai = a[..., None].astype(np.uint16)
            d = (cols - bg).astype(np.uint16)                      # >= 0 by construction
            val = bg.astype(np.uint16)[:, None, None, :] + ((d[:, None, None, :] * ai) >> 8)
            np.clip(val, 0, 255, out=val)
            blended = val.astype(np.uint8)
            for j, b in enumerate(group):
                y0, x0 = b.r * tile_h, b.c * tile_w
                canvas[y0:y0 + th, x0:x0 + tw] = blended[j]
