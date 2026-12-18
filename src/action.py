"""Action detection from cheap signals -- no pose model, no extra dependency.

The only per-frame information is a bounding box plus an instance mask per
person, so the tracker works on the **2-D displacement of the head region**:

    head ROI (around the top slice of the silhouette)
        -> cv2.phaseCorrelate against the previous frame's ROI
        -> sub-pixel (dx, dy), normalised by head size
        -> two 1-D signals, yaw and pitch

Classification follows the hysteresis zero-crossing rule used by
`irlume`'s liveness crate (Rust), which is the same shape as the classic
Kapoor & Rosalind real-time nod/shake detector:

    median m, amp = range * 0.25
    label +1 above m+amp, -1 below m-amp, otherwise HOLD the previous sign
    count +1 <-> -1 transitions

The dead-band is not decoration.  Counting sign changes of the raw derivative
inflates on bbox jitter: measured on a **completely still** interview clip, that
naive version reported shake/nod on 40% of frames.  Range alone is no better --
irlume's notes record a still face with yaw_range 0.48-0.61 but ZERO crossings,
against 6-7 crossings for a real shake.  Crossing count is the discriminator;
range is only the amplitude gate, and the orthogonal axis gets a veto.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class ActionTracker:
    """instance index -> "shake" / "nod" / "still"."""

    SHAKE = "shake"
    NOD = "nod"
    STILL = "still"          # reserved name; any registry key may be returned

    def __init__(self, cfg: dict):
        a = dict(cfg.get("action", {}))
        self.enabled = bool(a.get("enabled", False))
        self.window = max(6, int(a.get("window", 18)))
        self.head_frac = float(a.get("head_frac", 0.42))
        self.roi_pad = float(a.get("roi_pad", 0.35))
        self.min_response = float(a.get("min_response", 0.05))
        self.amp_frac = float(a.get("amp_frac", 0.25))

        # Schmitt trigger on amplitude.  A single threshold chatters: measured on
        # the shake clip the amplitude's MEDIAN sits right at the 0% -false-positive
        # threshold, so half the windows of a genuine shake fall below it and the
        # phrase drops out mid-gesture (observed: 57 frames on, 30 off, 43 on).
        # Turn ON at `min_amplitude`, stay on until it falls under `off_amplitude`.
        self.min_amplitude = float(a.get("min_amplitude", 0.05))
        self.off_amplitude = float(a.get("off_amplitude", 0.4 * self.min_amplitude))
        self.min_crossings = int(a.get("min_crossings", 2))
        # The dominant axis has to beat the other by this factor, otherwise the
        # gesture is ambiguous and we stay still.  Without it a nod leaks into
        # the shake branch through stray horizontal motion in the tracker.
        self.dominance = float(a.get("dominance", 1.6))

        self.fps = float(a.get("fps", 15.0))
        self.hold_frames = max(1, int(round(float(a.get("hold_seconds", 1.0)) * self.fps)))
        # Release only after the gesture has been absent this long.  Releasing on
        # the first "still" window makes the phrase flicker on and off.
        self.release_frames = max(1, int(round(float(a.get("release_seconds", 0.8))
                                               * self.fps)))
        # A single confident-looking window is not an action.  Without this
        # debounce, one noisy window triggers the hold and the phrase stays on
        # for hold+release frames -- measured on a completely still clip that
        # turned a 1% window-level error rate into 67% of frames lit.
        self.trigger_frames = max(1, int(round(float(a.get("trigger_seconds", 0.4))
                                               * self.fps)))
        self._t = 0
        self._lock: Dict[int, list] = {}          # inst -> [kind, hold_until, last_seen]
        self._streak: Dict[int, list] = {}        # inst -> [kind, count]
        self._active: Dict[int, str] = {}         # inst -> kind currently latched

        # --- action registry --------------------------------------------------
        # Each entry names the tracked axis and the phrase drawn inside the
        # silhouette.  Adding an action is a config edit, not a code change: the
        # renderer builds one atom set per entry and the tracker classifies
        # against all of them.
        kinds = a.get("kinds") or {
            "shake": {"axis": "yaw", "text": "人在摇头"},
            "nod": {"axis": "pitch", "text": "人在点头"},
        }
        self.kinds: Dict[str, dict] = {}
        for name, spec in kinds.items():
            ax = str(spec.get("axis", "yaw")).lower()
            self.kinds[name] = {
                "axis": 0 if ax in ("yaw", "x", "horizontal") else 1,
                "text": str(spec.get("text", "")),
            }
        self.shake_text = next((k["text"] for k in self.kinds.values()
                                if k["axis"] == 0), "")
        self.nod_text = next((k["text"] for k in self.kinds.values()
                              if k["axis"] == 1), "")

        self._hist: Dict[int, deque] = {}
        self._roi: Dict[int, np.ndarray] = {}
        self._roi_box: Dict[int, tuple] = {}
        self._acc: Dict[int, tuple] = {}
        self.state: Dict[int, str] = {}
        self.last_shift: Dict[int, Tuple[float, float]] = {}

    # ------------------------------------------------------------------
    def _head_box(self, inst_map: np.ndarray, k: int, gray: np.ndarray):
        """Pixel ROI around the top slice of instance k, plus its size."""
        ys, xs = np.nonzero(inst_map == k)
        if ys.size < 4:
            return None
        y0, y1 = int(ys.min()), int(ys.max())
        cut = y0 + max(1.0, self.head_frac * (y1 - y0 + 1))
        m = ys < cut
        if m.sum() < 3:
            return None
        h, w = gray.shape[:2]
        th, tw = inst_map.shape
        sx, sy = w / tw, h / th                       # cell -> pixel
        cx = float(xs[m].mean()) * sx
        cy = float(ys[m].mean()) * sy
        hw = max(4.0, float(np.ptp(xs[m]) + 1) * sx)  # head width  in px
        hh = max(4.0, float(np.ptp(ys[m]) + 1) * sy)  # head height in px
        x0 = int(max(0, cx - hw * (0.5 + self.roi_pad)))
        x1 = int(min(w, cx + hw * (0.5 + self.roi_pad)))
        y0p = int(max(0, cy - hh * (0.5 + self.roi_pad)))
        y1p = int(min(h, cy + hh * (0.5 + self.roi_pad)))
        if x1 - x0 < 8 or y1p - y0p < 8:
            return None
        return x0, y0p, x1, y1p, hw, hh, cx, cy

    # ------------------------------------------------------------------
    def update(self, det, gray: Optional[np.ndarray] = None,
               fresh: bool = True) -> Dict[int, str]:
        """Call on EVERY frame; pass `fresh=True` on inference frames.

        The mask only refreshes every N frames, so sampling the head centroid at
        the inference rate would alias a ~2 Hz head shake (4 Hz sampling at
        --detect-every 3 on 12 fps footage).  Instead the ROI **position** is
        re-anchored on inference frames and then held fixed, and every frame
        phase-correlates the current window against the previous one.  That gives
        a per-frame, sub-pixel head trajectory at the cost of one small FFT.
        """
        if not self.enabled or gray is None:
            return dict(self.state)
        im = det.inst_map if det is not None else None

        if fresh and im is not None:
            seen = set()
            for k in range(int(im.max()) + 1):
                box = self._head_box(im, k, gray)
                if box is None:
                    continue
                seen.add(k)
                self._roi_box[k] = box[:4] + box[4:6]        # x0,y0,x1,y1,hw,hh
            for k in list(self._roi_box):                    # person left frame
                if k not in seen:
                    self._roi_box.pop(k, None)
                    self._roi.pop(k, None)
                    self._hist.pop(k, None)
                    self._acc.pop(k, None)
                    self.state.pop(k, None)
                    self._lock.pop(k, None)
                    self._streak.pop(k, None)
                    self._active.pop(k, None)

        for k, b in list(self._roi_box.items()):
            x0, y0, x1, y1, hw, hh = b
            roi = gray[y0:y1, x0:x1].astype(np.float32)
            prev = self._roi.get(k)
            self._roi[k] = roi
            ax, ay = self._acc.get(k, (0.0, 0.0))
            if prev is not None and prev.shape == roi.shape:
                (dx, dy), resp = cv2.phaseCorrelate(prev, roi)
                if resp >= self.min_response:
                    ax, ay = ax + dx, ay + dy
                    self._acc[k] = (ax, ay)
                    self._hist.setdefault(k, deque(maxlen=self.window)).append(
                        (ax / hw, ay / hh))                  # head widths of travel
            else:
                self._acc[k] = (ax, ay)
        self._t += 1
        for k, h in self._hist.items():
            got = self._classify(h, k)
            if got != self.STILL:
                self._active[k] = got
            else:
                self._active.pop(k, None)
            held = self._lock.get(k)
            if got != self.STILL:
                st = self._streak.setdefault(k, [got, 0])
                if st[0] == got:
                    st[1] += 1
                else:
                    st[0], st[1] = got, 1
                if st[1] >= self.trigger_frames:
                    # (re)trigger: hold, and remember when it was last seen
                    self._lock[k] = [got, self._t + self.hold_frames, self._t]
                    self.state[k] = got
                    continue
            else:
                self._streak.pop(k, None)
            if held is None:
                self.state[k] = self.STILL
                continue
            last = max(held[2], self._t if self._t < held[1] else held[2])
            if self._t < held[1] or self._t - last < self.release_frames:
                self.state[k] = held[0]          # still sticky
                if self._t < held[1]:
                    held[2] = self._t
            else:
                self._lock.pop(k, None)
                self.state[k] = self.STILL
        return dict(self.state)

    # ------------------------------------------------------------------
    @staticmethod
    def _crossings(sig: np.ndarray, amp_frac: float) -> int:
        """Hysteresis zero-crossing count (dead-band holds the previous sign)."""
        if sig.size < 4:
            return 0
        m = float(np.median(sig))
        amp = float(np.ptp(sig)) * amp_frac
        if amp <= 0:
            return 0
        lab = np.zeros(sig.size, np.int8)
        lab[sig > m + amp] = 1
        lab[sig < m - amp] = -1
        n = 0
        last = 0
        for v in lab:
            if v == 0:
                continue                              # hold previous sign
            if last != 0 and v != last:
                n += 1
            last = v
        return n

    def _classify(self, hist: deque, inst: int = -1) -> str:
        """Pick the action whose axis actually oscillates.

        Evidence is gathered per axis, then the LARGEST amplitude wins provided
        it also clears its own amplitude/crossing gates and beats the other axis
        by `dominance`.  Checking one action's gate first and returning (which is
        what the published rule does) makes a nod fall into the shake branch as
        soon as the tracker reports any stray horizontal motion.
        """
        if len(hist) < self.window // 2:
            return self.STILL
        arr = np.asarray(hist, dtype=np.float32)
        t = np.arange(arr.shape[0], dtype=np.float32)
        if arr.shape[0] >= 4:                       # accumulated signal drifts
            for ax in (0, 1):
                arr[:, ax] -= np.polyval(np.polyfit(t, arr[:, ax], 1), t)
        amp, cross = {}, {}
        for ax in (0, 1):
            amp[ax] = float(np.ptp(arr[:, ax]))
            cross[ax] = self._crossings(arr[:, ax], self.amp_frac)

        # latched action keeps its latch until the axis really goes quiet
        prev = self._active.get(inst)
        if prev:
            ax = self.kinds[prev]["axis"]
            if amp[ax] >= self.off_amplitude:
                return prev

        best, best_amp = None, 0.0
        for name, spec in self.kinds.items():
            ax = spec["axis"]
            other = 1 - ax
            if amp[ax] < self.min_amplitude or cross[ax] < self.min_crossings:
                continue
            if amp[ax] < self.dominance * max(amp[other], 1e-6):
                continue                            # ambiguous -- not this one
            if amp[ax] > best_amp:
                best, best_amp = name, amp[ax]
        return best if best is not None else self.STILL

    # ------------------------------------------------------------------
    def text_glyphs(self, cs, inst: int):
        """Character indices drawn inside an acting silhouette."""
        kind = self.state.get(inst)
        spec = self.kinds.get(kind) if kind else None
        txt = spec["text"] if spec else ""
        if not txt:
            return None
        try:
            return np.array([cs.index(ch) for ch in txt], np.int16)
        except KeyError:
            return None
