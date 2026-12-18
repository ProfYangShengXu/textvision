"""TextVision -- real-time video -> text-art engine.

    # P1: pure ASCII, no detection
    python src/main.py --input input/people-detection.mp4 --output output/p1_ascii.mp4 --no-detect

    # P2/P3: YOLO-seg driven semantic render
    python src/main.py --input input/people-detection.mp4 --output output/p2.mp4 --style semantic

    # P4: webcam
    python src/main.py --camera 0 --style unified --no-write

Everything is one pipeline; `--no-detect` simply skips the detector, which is how
the renderer was brought up and debugged in isolation.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from charset import DEFAULT_CONFIG, CharSet, load_config
from perf import FpsMeter, Perf
from render import Detection, TextRenderer

DEFAULT_FONTS = {
    "mono": r"C:\Windows\Fonts\consola.ttf",
    "cjk": r"C:\Windows\Fonts\msyh.ttc",
    # weight variants (used by art glyph_levels) -- a real type hierarchy needs
    # more than one weight, otherwise every cell looks machine-stamped
    "mono@light": r"C:\Windows\Fonts\consola.ttf",      # no light mono on Windows
    "mono@regular": r"C:\Windows\Fonts\consola.ttf",
    "mono@bold": r"C:\Windows\Fonts\consolab.ttf",
    "cjk@light": r"C:\Windows\Fonts\msyhl.ttc",
    "cjk@regular": r"C:\Windows\Fonts\msyh.ttc",
    "cjk@bold": r"C:\Windows\Fonts\msyhbd.ttc",
    # Source Han Sans ships on Windows as Noto Sans SC -- same typeface, variable
    "han": r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    "extb": r"C:\Windows\Fonts\simsunb.ttf",
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("textvision", description="video -> text art")
    src = p.add_argument_group("input/output")
    src.add_argument("--input", "-i", default=os.path.join(ROOT, "input", "people-detection.mp4"))
    src.add_argument("--output", "-o", default=os.path.join(ROOT, "output", "out.mp4"))
    src.add_argument("--camera", type=int, default=None, help="webcam index (overrides --input)")
    src.add_argument("--no-write", action="store_true", help="do not write a video (camera preview)")
    src.add_argument("--show", action="store_true", help="cv2.imshow preview (press q to quit)")
    src.add_argument("--limit", type=int, default=0, help="process at most N frames (0=all)")
    src.add_argument("--start", type=float, default=0.0, help="skip N seconds of input")
    src.add_argument("--out-fps", type=float, default=0.0, help="output fps (0 = source fps)")

    r = p.add_argument_group("render")
    r.add_argument("--config", default=DEFAULT_CONFIG)
    r.add_argument("--overlay", default=None,
                   help="variant overlay merged onto --config (e.g. configs/simple_quad.json)")
    r.add_argument("--style", default="semantic", choices=["semantic", "unified"])
    r.add_argument("--work", default="640x360", help="analysis resolution WxH")
    r.add_argument("--scale", type=int, default=2, help="glyph render scale (output = work*scale)")
    r.add_argument("--fit", default="crop", choices=["crop", "pad", "stretch"],
                   help="how to fit the source aspect to the work grid")
    r.add_argument("--font-mono", default=DEFAULT_FONTS["mono"])
    r.add_argument("--font-cjk", default=DEFAULT_FONTS["cjk"])
    r.add_argument("--font-han", default=DEFAULT_FONTS["han"],
                   help="Source Han Sans / Noto Sans SC (variable font)")
    r.add_argument("--no-hud", action="store_true")
    r.add_argument("--tonemap", default="clahe", choices=["clahe", "percentile", "none"],
                   help="local contrast before ramp lookup (dark footage needs it)")
    r.add_argument("--still", default="", help="write a PNG of one processed frame and exit")
    r.add_argument("--still-at", type=int, default=30, help="frame number for --still")
    r.add_argument("--hud-label", default="", help="extra ASCII text shown in the HUD")
    r.add_argument("--card", dest="card", action="store_true", default=None,
                   help="white-paper mode: only detected objects get ink")
    r.add_argument("--no-card", dest="card", action="store_false",
                   help="force the dark ASCII-field renderer")
    r.add_argument("--no-art", action="store_true",
                   help="disable the art pass (grade/bloom/type hierarchy/temporal stability)")
    r.add_argument("--style-switch-at", type=int, default=0,
                   help="switch to the other style after N frames (single-file A/B demo)")

    d = p.add_argument_group("detection")
    d.add_argument("--no-detect", action="store_true", help="P1 mode: ASCII only")
    d.add_argument("--model", default=os.path.join(ROOT, "models", "yolov8n-seg.pt"))
    d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--conf", type=float, default=0.35)
    d.add_argument("--iou", type=float, default=0.5)
    d.add_argument("--detect-every", type=int, default=3, help="run YOLO every N frames")
    d.add_argument("--device", default="cpu", help="cpu | xpu | intel:gpu (OpenVINO)")

    p.add_argument("--report", default="", help="write perf JSON here")
    p.add_argument("--quiet", action="store_true")
    return p


def parse_work(s: str):
    w, _, h = s.lower().partition("x")
    return int(w), int(h)


def open_source(args, quiet=False):
    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(args.camera)
        src_fps, label = 30.0, f"camera:{args.camera}"
    else:
        if not os.path.exists(args.input):
            raise SystemExit(f"input not found: {args.input}")
        cap = cv2.VideoCapture(args.input)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        label = os.path.basename(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source: {args.camera if args.camera is not None else args.input}")
    if args.start > 0 and args.camera is None:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    if not quiet:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[src] {label}  {w}x{h} @ {src_fps:.1f}fps"
              + (f"  {n} frames ({n/max(src_fps,1):.1f}s)" if n > 0 else ""))
    return cap, src_fps, label


def fit_frame(frame, work_w: int, work_h: int, mode: str):
    """Bring the frame to the analysis aspect *before* detection and rendering.

    Done here (not inside the renderer) so the masks YOLO returns and the pixels
    the renderer sees stay in the same geometry -- stretching a 4:3 webcam frame
    into a 16:9 grid otherwise skews both the art and the mask alignment.
    """
    h, w = frame.shape[:2]
    ta = work_w / work_h
    sa = w / h
    if mode == "stretch" or abs(sa - ta) < 0.01:
        return frame
    if mode == "crop":
        if sa > ta:                                  # too wide -> trim sides
            nw = int(round(h * ta))
            x = (w - nw) // 2
            return frame[:, x:x + nw]
        nh = int(round(w / ta))                      # too tall -> trim top/bottom
        y = (h - nh) // 2
        return frame[y:y + nh, :]
    # pad: letterbox with black bars
    nw, nh = (w, int(round(w / ta))) if sa > ta else (int(round(h * ta)), h)
    canvas = np.zeros((nh, nw, 3), dtype=frame.dtype)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = frame
    return canvas


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.still:
        args.no_write = True   # --still is a debug path: no video encode
    cfg = load_config(args.config, args.overlay)
    cs = CharSet.build(cfg, args.style)
    work_w, work_h = parse_work(args.work)

    # base faces + weight variants; a variant that is missing on this machine is
    # simply dropped and GlyphAtlas falls back to the regular face
    fonts = {}
    for _v, _p in (("light", r"C:\Windows\Fonts\msyhl.ttc"),
                   ("regular", args.font_cjk),
                   ("bold", r"C:\Windows\Fonts\msyhbd.ttc")):
        fonts[f"cjk@{_v}"] = _p
    for _v, _p in (("light", args.font_mono),
                   ("regular", args.font_mono),
                   ("bold", r"C:\Windows\Fonts\consolab.ttf")):
        fonts[f"mono@{_v}"] = _p
    fonts["mono"] = args.font_mono
    fonts["cjk"] = args.font_cjk
    for k in [k for k, v in fonts.items() if not os.path.exists(v)]:
        if k in ("mono", "cjk"):
            raise SystemExit(f"font missing ({k}): {fonts[k]}")
        print(f"[font] variant unavailable, falling back to the base face: {k}")
        del fonts[k]

    if args.no_art:
        cfg.setdefault("art", {})["enabled"] = False
    if args.card is not None:
        cfg.setdefault("card", {})["enabled"] = bool(args.card)

    # card mode uses Source Han Sans (shipped on Windows as Noto Sans SC, the same
    # typeface) as a variable font: one file, weights selected via the wght axis
    card_on = bool(cfg.get("card", {}).get("enabled", False))
    if card_on:
        han = args.font_han
        if not os.path.exists(han):
            raise SystemExit(f"Source Han Sans / Noto Sans SC not found: {han}")
        for _vk, _w in (("light", 320), ("regular", 520), ("bold", 820)):
            fonts[f"cjk@{_vk}"] = f"{han}#wght={_w}"
            fonts[f"mono@{_vk}"] = f"{han}#wght={_w}"
        fonts["cjk"] = f"{han}#wght=520"
        fonts["mono"] = f"{han}#wght=520"
        # CJK Ext-B ideographs (e.g. 𠈌) are absent from Source Han Sans; route
        # them to SimSun-ExtB instead of rendering a blank box
        extb = DEFAULT_FONTS["extb"]
        if os.path.exists(extb):
            fonts["extb"] = extb

    cache_dir = os.path.join(ROOT, "assets", "atlas_cache")
    t_build = time.perf_counter()

    if card_on:
        from card import CardRenderer
        renderers = [CardRenderer(cs, cfg, fonts, work_w=work_w, work_h=work_h,
                                  scale=args.scale, cache_dir=cache_dir,
                                  verbose=not args.quiet, hud=not args.no_hud,
                                  hud_label=args.hud_label or "people only",
                                  tonemap=args.tonemap)]
        return run_pipeline(args, cfg, cs, renderers, renderers[0],
                            (time.perf_counter() - t_build) * 1000.0, fonts)

    style_names = [args.style]
    if args.style_switch_at > 0:
        style_names.append("unified" if args.style == "semantic" else "semantic")
    STYLE_LABEL = {"semantic": "STYLE A semantic vocab", "unified": "STYLE B unified glyphs"}
    renderers = []
    for sname in style_names:
        scs = cs if sname == args.style else CharSet.build(cfg, sname)
        label = STYLE_LABEL.get(sname, sname) + (f" / {args.hud_label}" if args.hud_label else "")
        renderers.append(TextRenderer(scs, cfg, fonts, work_w=work_w, work_h=work_h,
                                      scale=args.scale, cache_dir=cache_dir,
                                      verbose=not args.quiet, hud=not args.no_hud,
                                      tonemap=args.tonemap, hud_label=label))
    renderer = renderers[0]
    build_ms = (time.perf_counter() - t_build) * 1000.0

    return run_pipeline(args, cfg, cs, renderers, renderer, build_ms, fonts)


def run_pipeline(args, cfg, cs, renderers, renderer, build_ms, fonts) -> int:
    work_w, work_h = parse_work(args.work)
    seg = None
    if not args.no_detect:
        from detect import Segmenter
        seg = Segmenter(args.model, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                        device=args.device, verbose=not args.quiet)
        seg.warmup(renderer.cols, renderer.rows, cs)

    if not args.quiet:
        _thr = getattr(renderer, "edge_thr", None)
        if args.overlay:
            print(f"[cfg] overlay={os.path.basename(args.overlay)}")
        print(f"[cfg] style={args.style} work={args.work} scale={args.scale} "
              f"grid={renderer.grid}"
              + (f" edge_thr={_thr}" if _thr is not None else "")
              + f" detect_every={args.detect_every if seg else 'off'}")
        _at = renderer.atlas
        if isinstance(_at, dict):          # card mode: one atlas per glyph size
            _at = next(iter(_at.values()))
        print(f"[atlas] build={_at.build_ms:.0f}ms cache_hit={_at.cache_hit} "
              f"total_setup={build_ms:.0f}ms")

    cap, src_fps, label = open_source(args, args.quiet)
    out_fps = args.out_fps or (src_fps if args.camera is None else 30.0)
    writer = None
    if not args.no_write:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, out_fps,
                                 (renderer.out_w, renderer.out_h))
        if not writer.isOpened():
            raise SystemExit(f"cannot open writer: {args.output}")
        if not args.quiet:
            print(f"[out] {args.output}  {renderer.out_w}x{renderer.out_h} @ {out_fps:.1f}fps")

    perf = Perf()
    meter = FpsMeter()
    det: Detection | None = None
    idx = 0
    log_every = 20
    t_start = time.perf_counter()

    try:
        while True:
            with perf.stage("decode"):
                ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if len(renderers) > 1 and args.style_switch_at and idx > args.style_switch_at:
                renderer = renderers[1]          # single-file A/B demo

            if frame.shape[1] != work_w or frame.shape[0] != work_h:
                frame = fit_frame(frame, work_w, work_h, args.fit)

            if seg is not None:
                if (idx - 1) % max(1, args.detect_every) == 0:
                    with perf.stage("detect"):
                        det = seg.infer(frame, renderer.cols, renderer.rows, cs)
                elif det is not None:
                    det.age += 1                # reuse masks, keep rendering
            else:
                det = None

            with perf.stage("render"):
                out = renderer.render(frame, det, index=idx)

            if writer is not None:
                with perf.stage("write"):
                    writer.write(out)

            perf.tick()
            if args.still and idx >= args.still_at:
                os.makedirs(os.path.dirname(os.path.abspath(args.still)) or ".", exist_ok=True)
                cv2.imwrite(args.still, out)
                print(f"[still] {args.still} (frame {idx})")
                break
            fps_now = meter.tick()
            if args.show:
                cv2.imshow("textvision", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if not args.quiet and idx % log_every == 0:
                print(f"  frame {idx:5d}  {perf.line()}  det_age={det.age if det else '-'}")

            if args.limit and idx >= args.limit:
                break
            if args.camera is not None and cv2.waitKey(1) & 0xFF == 27:
                break
    except KeyboardInterrupt:
        print("\n[!] interrupted")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    s = perf.summary()
    if seg is not None and seg.infer_count and not seg.any_totals():
        print("[!] WARNING: every inference returned zero detections -- the output "
              "is empty paper. Check --conf / --model / class names.")
    print("\n" + "=" * 66)
    print(f"frames={s['frames']}  wall={s['wall_s']}s  end-to-end FPS={s['e2e_fps']}")
    st = s["stages_avg_ms"]
    print(f"  detect  : {st.get('detect', 0.0):8.2f} ms/frame-avg "
          f"({s['stages_calls'].get('detect', 0)} calls, "
          f"{st.get('detect', 0.0) * s['stages_calls'].get('detect', 0) / max(s['frames'],1):.2f} ms/frame amortised)")
    print(f"  render  : {st.get('render', 0.0):8.2f} ms")
    print(f"  decode  : {st.get('decode', 0.0):8.2f} ms")
    print(f"  write   : {st.get('write', 0.0):8.2f} ms")
    print(f"  render-only FPS (decode+render+write, no det): "
          f"{1.0 / max(1e-6, (st.get('decode',0)+st.get('render',0)+st.get('write',0))/1000.0):.1f}")
    print("=" * 66)

    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
        perf.dump(args.report)
        print(f"[report] {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
