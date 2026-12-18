"""Detection accuracy sweep, v2.

Reference = the UNION of person boxes found by every configuration (deduped by
IoU).  That makes "recall" mean "found everyone that any setting managed to
find", which is the property we actually care about on screen: a missed person
is a person that never gets rendered as text words.
"""
import sys, time
import numpy as np
import cv2
sys.path.insert(0, 'src')
from ultralytics import YOLO

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDS = ['input/people-detection.mp4', 'input/head-pose-face-detection-female-and-male.mp4']

frames = []
for v in VIDS:
    cap = cv2.VideoCapture(f'{ROOT}/{v}')
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(0, n, max(1, n // 25)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
print(f'{len(frames)} sample frames', flush=True)


def persons(model, img, imgsz, conf):
    r = model.predict(img, imgsz=imgsz, conf=conf, iou=0.5, device='cpu',
                      verbose=False, retina_masks=False)[0]
    out = []
    if r.boxes is not None and len(r.boxes):
        cls = r.boxes.cls.cpu().numpy().astype(int)
        xyxy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        for i in range(len(cls)):
            if model.names[int(cls[i])] == 'person':
                out.append((xyxy[i], float(cf[i])))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


m8 = YOLO(f'{ROOT}/models/yolov8n-seg.pt')
m11 = YOLO(f'{ROOT}/models/yolo11n-seg.pt')

configs = [
    ('yolov8n 416 c.35 (CURRENT)', m8, 416, 0.35),
    ('yolov8n 416 c.25', m8, 416, 0.25),
    ('yolov8n 416 c.15', m8, 416, 0.15),
    ('yolov8n 512 c.25', m8, 512, 0.25),
    ('yolov8n 640 c.25', m8, 640, 0.25),
    ('yolo11n 416 c.25', m11, 416, 0.25),
    ('yolo11n 640 c.25', m11, 640, 0.25),
    ('yolo11n 1024 c.15', m11, 1024, 0.15),
]

results = {}
for name, model, imgsz, conf in configs:
    model.predict(frames[0], imgsz=imgsz, conf=conf, device='cpu', verbose=False)
    per_frame, ts = [], []
    for f in frames:
        per_frame.append(persons(model, f, imgsz, conf))
    for _ in range(3):
        t = time.perf_counter()
        model.predict(frames[0], imgsz=imgsz, conf=conf, device='cpu', verbose=False)
        ts.append((time.perf_counter() - t) * 1000)
    results[name] = (per_frame, float(np.median(ts)))
    print(f'  ran {name}', flush=True)

# union reference
union = []
for i in range(len(frames)):
    boxes = []
    for name, (pf, _ms) in results.items():
        for b, c in pf[i]:
            if not any(iou(b, u) >= 0.6 for u in boxes):
                boxes.append(b)
    union.append(boxes)

print('\nreference persons/frame: %.2f' % np.mean([len(u) for u in union]))
print(f'{"config":28s} {"recall":>7s} {"extra":>6s} {"n":>4s} {"ms":>7s}')
base = None
for name, (pf, ms) in results.items():
    tp = extra = 0
    for i, U in enumerate(union):
        matched = [False] * len(pf[i])
        for ub in U:
            hit = False
            for j, (pb, _c) in enumerate(pf[i]):
                if not matched[j] and iou(ub, pb) >= 0.5:
                    matched[j] = True
                    hit = True
                    break
            if hit:
                tp += 1
        extra += sum(1 for m in matched if not m)
    n = sum(len(u) for u in union)
    line = f'{name:28s} {tp/n:6.1%} {extra:6d} {n:4d} {ms:6.1f}'
    print(line, flush=True)
