"""Instance segmentation front-end (YOLOv8n-seg / YOLO11n-seg, CPU).

Deliberately nano-only: this box has no dGPU and no CUDA, so a small model run
every N frames beats a big model run never.  The detector's only job is to hand
the renderer a per-category *coverage grid* -- it never sees pixel colours and
the renderer never sees raw masks.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from charset import CharSet
from render import Detection


class Segmenter:
    def __init__(self, model_path: str = "models/yolov8n-seg.pt", imgsz: int = 640,
                 conf: float = 0.35, iou: float = 0.5, device: str = "cpu",
                 verbose: bool = True, half: bool = False):
        from ultralytics import YOLO  # lazy: P1/ASCII-only mode must not need torch

        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.model = YOLO(model_path)
        self.names = self.model.names
        self.infer_count = 0
        self._totals = 0
        if verbose:
            n_params = sum(p.numel() for p in self.model.model.parameters())
            print(f"[detect] {model_path}  imgsz={imgsz} conf={conf} device={device} "
                  f"params={n_params/1e6:.2f}M classes={len(self.names)}")

    # ------------------------------------------------------------------
    def infer(self, frame_bgr: np.ndarray, cols: int, rows: int, cs: CharSet,
              retina_masks: bool = True) -> Detection:
        """Run one inference and reduce masks to a (cats, rows, cols) coverage grid."""
        t0 = time.perf_counter()
        res = self.model.predict(
            frame_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            device=self.device, verbose=False, retina_masks=retina_masks,
        )[0]
        self.infer_count += 1
        self._totals += len(res.boxes) if res.boxes is not None else 0

        cat_cov: Dict[str, np.ndarray] = {}
        counts: Dict[str, int] = {}
        boxes: List[Tuple[int, int, int, int, str, float]] = []
        inst_map = np.full((rows, cols), -1, np.int32)

        if res.masks is not None and len(res.masks) > 0:
            # NOTE: ultralytics hands back 0/1 **uint8**, not 0/255.  Resizing that
            # directly makes INTER_AREA round every partial cell back to 0, which
            # silently turns the coverage threshold into 0.5 and eats the rim of
            # every silhouette (arms, hair, shoulders).  Cast to float first.
            masks = res.masks.data.cpu().numpy().astype(np.float32)
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            xyxy = res.boxes.xyxy.cpu().numpy()
            # group instances by category so we resize each mask only once
            for i in range(masks.shape[0]):
                name = self.names.get(int(clss[i]), str(clss[i]))
                cat = cs.category_of(name)
                cov = cv2.resize(masks[i], (cols, rows), interpolation=cv2.INTER_AREA)
                inst_map[cov > 0.5] = i          # this cell belongs to instance i
                if cat in cat_cov:
                    np.maximum(cat_cov[cat], cov, out=cat_cov[cat])
                else:
                    cat_cov[cat] = cov.astype(np.float32)
                counts[cat] = counts.get(cat, 0) + 1
                x1, y1, x2, y2 = xyxy[i]
                boxes.append((int(x1), int(y1), int(x2), int(y2), name, float(confs[i])))

        ms = (time.perf_counter() - t0) * 1000.0
        return Detection(cat_cov=cat_cov, counts=counts, boxes=boxes,
                         inst_map=inst_map, age=0, infer_ms=ms)

    def any_totals(self) -> bool:
        """True if any inference so far produced at least one box."""
        return self._totals > 0

    # ------------------------------------------------------------------
    def warmup(self, cols: int, rows: int, cs: CharSet) -> None:
        """First inference is much slower (lazy init + thread pool); do it up front."""
        dummy = np.zeros((rows * 12, cols * 8, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        self.infer(dummy, cols, rows, cs, retina_masks=False)
        print(f"[detect] warmup {1000*(time.perf_counter()-t0):.0f} ms")
