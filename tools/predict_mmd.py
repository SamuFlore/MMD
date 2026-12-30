"""Multimodal RGB+IR+Depth3 inference with optional TTA, Weighted Boxes Fusion (WBF), and results.zip packaging.

Supports:
- Single-model or multi-model / multi-fold WBF ensemble (pure NumPy, no extra dependencies).
- Synchronized 9-channel horizontal-flip + multi-scale Test-Time Augmentation (TTA).
- Strict competition compliance: every test image gets a .txt file (empty if 0 detections),
  top 100 boxes sorted by confidence, coordinates clipped to [0, 1], valid class IDs 0..11,
  packaged directly into `results.zip`.
- Optional immediate exact competition evaluation when `--gt-dir` is provided.
"""

from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from ultralytics.data.multimodal import read_three_modal_image
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils import nms, ops

from eval_competition import evaluate, print_report


def _letterbox_pad_multimodal(
    img: np.ndarray, imgsz: int = 1024, stride: int = 32, pad_stride: float = 0.5
) -> tuple[np.ndarray, tuple[tuple[float, float], tuple[int, int]]]:
    """Resize and pad 7- or 9-channel multimodal image matching DetectionValidator (pad=0.5).

    Always preserves border padding (`pad_stride=0.5` -> >=16px margin on all sides),
    avoiding the zero-padding edge degradation observed on exact stride-multiple 16:9 inputs.
    RGB borders use 114; IR and Depth3 borders use 0 (invalid).
    """
    h0, w0, c = img.shape
    r = imgsz / max(h0, w0)
    nw, nh = min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)
    if (nw, nh) != (w0, h0):
        rz = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if rz.ndim == 2:
            rz = rz[..., None]
    else:
        rz = img

    H = int(math.ceil(nh / float(stride) + pad_stride)) * stride
    W = int(math.ceil(nw / float(stride) + pad_stride)) * stride
    py, px = (H - nh) // 2, (W - nw) // 2

    canvas = np.full((H, W, c), 114, dtype=np.uint8)
    if c == 9:
        canvas[..., 3:] = 0
    canvas[py : py + nh, px : px + nw] = rz
    return canvas, ((nw / w0, nh / h0), (px, py))


def _predict_single_view(
    model: YOLO,
    img_raw: np.ndarray,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    hflip: bool,
    device: str,
    pad_stride: float = 0.5,
    multi_label: bool = True,
    half: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one forward view on a loaded 7- or 9-channel uint8 HWC numpy array.

    Returns normalized xyxy boxes (N, 4), scores (N,), labels (N,).
    """
    h0, w0, c = img_raw.shape
    im = np.ascontiguousarray(img_raw[:, ::-1, :]) if hflip else img_raw
    is_rtdetr = model.model.model[-1].__class__.__name__ == "RTDETRDecoder"

    if is_rtdetr:
        canvas = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        if canvas.ndim == 2:
            canvas = canvas[..., None]
        H, W = imgsz, imgsz
        rpad = None
    else:
        stride = int(max(model.model.stride)) if hasattr(model.model, "stride") else 32
        canvas, rpad = _letterbox_pad_multimodal(im, imgsz=imgsz, stride=stride, pad_stride=pad_stride)
        H, W = canvas.shape[:2]

    if c == 3:
        canvas = canvas[..., ::-1].copy()
    elif c == 9:
        canvas[..., 0:3] = canvas[..., 2::-1].copy()
        canvas[..., 3:6] = canvas[..., 5:2:-1].copy()

    ten = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1))).unsqueeze(0)
    use_cuda = device != "cpu" and torch.cuda.is_available()
    dev = torch.device(f"cuda:{device}" if use_cuda and device.isdigit() else ("cuda" if use_cuda else "cpu"))
    ten = ten.to(dev)
    use_half = half and dev.type == "cuda" and (not is_rtdetr)
    ten = (ten.half() if use_half else ten.float()) / 255.0

    with torch.no_grad():
        preds = model.model(ten)

    if is_rtdetr:
        raw = preds[0] if isinstance(preds, (list, tuple)) else preds  # (1, Q, 4+nc)
        b_xywh = raw[0, :, :4].float()  # normalized cx, cy, w, h in [0, 1]
        sc_mat = raw[0, :, 4:].float()  # (Q, nc) probabilities
        if multi_label:
            q_idx, c_idx = torch.where(sc_mat >= conf)
            if len(q_idx) == 0:
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            sc = sc_mat[q_idx, c_idx]
            if len(sc) > max_det:
                top = torch.topk(sc, max_det).indices
                q_idx, c_idx, sc = q_idx[top], c_idx[top], sc[top]
            xyxyn = ops.xywh2xyxy(b_xywh[q_idx]).cpu().numpy().astype(np.float32)
            scores = sc.cpu().numpy().astype(np.float32)
            cls = c_idx.cpu().numpy().astype(np.int64)
        else:
            sc, c_idx = sc_mat.max(dim=-1)
            keep = sc >= conf
            if not keep.any():
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            xyxyn = ops.xywh2xyxy(b_xywh[keep]).cpu().numpy().astype(np.float32)
            scores = sc[keep].cpu().numpy().astype(np.float32)
            cls = c_idx[keep].cpu().numpy().astype(np.int64)
            order = np.argsort(-scores)[:max_det]
            xyxyn, scores, cls = xyxyn[order], scores[order], cls[order]
    else:
        end2end = getattr(model.model, "end2end", False)
        det = nms.non_max_suppression(
            preds,
            conf,
            iou,
            multi_label=multi_label,
            max_det=max_det,
            end2end=end2end,
        )[0]
        if det is None or len(det) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        det = det.clone()
        det[:, :4] = ops.scale_boxes((H, W), det[:, :4], (h0, w0), ratio_pad=rpad)
        xyxyn = det[:, :4].cpu().numpy().astype(np.float32)
        scores = det[:, 4].cpu().numpy().astype(np.float32)
        cls = det[:, 5].cpu().numpy().astype(np.int64)
        xyxyn[:, [0, 2]] = np.clip(xyxyn[:, [0, 2]] / float(w0), 0.0, 1.0)
        xyxyn[:, [1, 3]] = np.clip(xyxyn[:, [1, 3]] / float(h0), 0.0, 1.0)

    if hflip:
        x1 = 1.0 - xyxyn[:, 2]
        x2 = 1.0 - xyxyn[:, 0]
        xyxyn[:, 0] = x1
        xyxyn[:, 2] = x2
    xyxyn = np.clip(xyxyn, 0.0, 1.0)
    return xyxyn, scores, cls


def weighted_boxes_fusion(
    boxes_list: list[np.ndarray],
    scores_list: list[np.ndarray],
    labels_list: list[np.ndarray],
    weights: list[float],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy Weighted Boxes Fusion (Solovyev et al.) on normalized [x1, y1, x2, y2] boxes."""
    w_arr = np.asarray(weights, dtype=np.float64)
    total_w = float(w_arr.sum())
    if total_w <= 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    # Collect per-class boxes: (score_weighted, raw_score, weight, x1, y1, x2, y2)
    per_cls: dict[int, list[tuple[float, float, float, np.ndarray]]] = {}
    for m_idx, (b, s, l) in enumerate(zip(boxes_list, scores_list, labels_list)):
        if len(b) == 0:
            continue
        mw = float(w_arr[m_idx])
        keep = s >= skip_box_thr
        for bi, si, li in zip(b[keep], s[keep], l[keep]):
            if bi[2] <= bi[0] or bi[3] <= bi[1]:
                continue
            per_cls.setdefault(int(li), []).append((float(si) * mw, float(si), mw, bi.astype(np.float64)))

    out_boxes, out_scores, out_labels = [], [], []
    for cid, items in per_cls.items():
        items.sort(key=lambda t: t[0], reverse=True)
        clusters_boxes: list[list[tuple[float, np.ndarray]]] = []  # list of (weighted_score, box)
        clusters_wbox: list[np.ndarray] = []  # current weighted average box per cluster
        clusters_sum_ws: list[float] = []  # sum of (score * weight) in cluster

        for ws, raw_s, mw, box in items:
            best_iou = -1.0
            best_idx = -1
            if clusters_wbox:
                wb = np.asarray(clusters_wbox, dtype=np.float64)
                ix1 = np.maximum(box[0], wb[:, 0])
                iy1 = np.maximum(box[1], wb[:, 1])
                ix2 = np.minimum(box[2], wb[:, 2])
                iy2 = np.minimum(box[3], wb[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                a1 = (box[2] - box[0]) * (box[3] - box[1])
                a2 = (wb[:, 2] - wb[:, 0]) * (wb[:, 3] - wb[:, 1])
                ious = inter / np.maximum(a1 + a2 - inter, 1e-12)
                idx = int(np.argmax(ious))
                best_iou = float(ious[idx])
                best_idx = idx

            if best_iou >= iou_thr and best_idx >= 0:
                clusters_boxes[best_idx].append((ws, box))
                new_sum = clusters_sum_ws[best_idx] + ws
                clusters_wbox[best_idx] = (clusters_wbox[best_idx] * clusters_sum_ws[best_idx] + box * ws) / new_sum
                clusters_sum_ws[best_idx] = new_sum
            else:
                clusters_boxes.append([(ws, box)])
                clusters_wbox.append(box.copy())
                clusters_sum_ws.append(ws)

        for c_items, wbox, sum_ws in zip(clusters_boxes, clusters_wbox, clusters_sum_ws):
            if conf_type == "max":
                fused_score = max(x[0] for x in c_items) / float(w_arr.max())
            else:
                # Standard WBF average over total model weight (penalizes boxes predicted by only 1 model)
                fused_score = sum_ws / total_w
            out_boxes.append(np.clip(wbox, 0.0, 1.0))
            out_scores.append(min(max(fused_score, 0.0), 1.0))
            out_labels.append(cid)

    if not out_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return (
        np.asarray(out_boxes, dtype=np.float32),
        np.asarray(out_scores, dtype=np.float32),
        np.asarray(out_labels, dtype=np.int64),
    )


def resolve_image_paths(source: str) -> list[Path]:
    p = Path(source)
    if p.is_file() and p.suffix.lower() == ".txt":
        paths = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            ip = Path(line)
            if not ip.is_absolute():
                ip = p.parent / ip
            paths.append(ip)
        return paths
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.is_file() and f.suffix[1:].lower() in IMG_FORMATS)
    raise FileNotFoundError(f"Unsupported source: {source}")


def main():
    parser = argparse.ArgumentParser(description="Multimodal prediction, TTA, WBF ensemble, and results.zip builder.")
    parser.add_argument("--weights", nargs="+", required=True, help="One or more trained .pt checkpoints")
    parser.add_argument("--model-weights", nargs="*", type=float, default=None, help="WBF weights per checkpoint")
    parser.add_argument("--model-powers", nargs="*", type=float, default=None, help="Confidence power calibration per checkpoint (auto 2.5 for RT-DETR in mixed ensemble)")
    parser.add_argument("--model-conf-thrs", nargs="*", type=float, default=None, help="Per-model min conf threshold before WBF (auto 0.20 for RT-DETR in mixed ensemble)")
    parser.add_argument("--model-imgszs", nargs="*", type=int, default=None, help="Explicit native imgsz per checkpoint")
    parser.add_argument("--source", type=str, required=True, help="Visible image directory or val .txt list")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for labels/ and results.zip")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--tta", action="store_true", help="Enable validated multi-scale + weighted HFlip TTA")
    parser.add_argument("--tta-scales", nargs="*", type=int, default=None, help="Explicit TTA imgsz list, e.g. 960 1024 1152 1280")
    parser.add_argument("--no-hflip", action="store_true", help="Disable horizontal flip views when --tta is set")
    parser.add_argument("--pad-stride", type=float, default=0.5, help="LetterBox border margin in stride multiples (0.5 matches val)")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.70, help="Per-model NMS IoU threshold")
    parser.add_argument("--wbf-iou", type=float, default=0.72, help="WBF cluster IoU threshold (> NMS iou prevents intra-view merge)")
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--no-half", action="store_true", help="Run FP32 instead of FP16 on CUDA")
    parser.add_argument("--gt-dir", type=str, default="", help="Optional GT labels dir for exact evaluation")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating results.zip")
    args = parser.parse_args()

    img_paths = resolve_image_paths(args.source)
    print(f"Found {len(img_paths)} images from {args.source}")

    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    dev = torch.device(f"cuda:{args.device}" if use_cuda and args.device.isdigit() else ("cuda" if use_cuda else "cpu"))
    use_half = (not args.no_half) and dev.type == "cuda"

    models = []
    channels_per_model = []
    is_rtdetr_list = []
    native_imgsz_list = []
    for idx_m, w in enumerate(args.weights):
        m = YOLO(w)
        ch = int(getattr(m.model, "yaml", {}).get("ch", 7))
        is_rtdetr = m.model.model[-1].__class__.__name__ == "RTDETRDecoder"
        ckpt_sz = None
        if isinstance(getattr(m, "ckpt", None), dict):
            ckpt_sz = m.ckpt.get("train_args", {}).get("imgsz", None)
        if args.model_imgszs:
            native_sz = int(args.model_imgszs[idx_m])
        elif is_rtdetr and ckpt_sz:
            native_sz = int(ckpt_sz)
        else:
            native_sz = int(args.imgsz)
        m.model.fuse().eval().to(dev)
        if use_half and not is_rtdetr:
            m.model.half()
        else:
            m.model.float()
        models.append(m)
        channels_per_model.append(ch)
        is_rtdetr_list.append(is_rtdetr)
        native_imgsz_list.append(native_sz)

    if args.model_weights:
        assert len(args.model_weights) == len(models), "Length of --model-weights must match --weights"
        m_weights = args.model_weights
    else:
        m_weights = [1.0] * len(models)

    mixed_paradigm = any(is_rtdetr_list) and not all(is_rtdetr_list)
    if args.model_powers:
        assert len(args.model_powers) == len(models)
        m_powers = args.model_powers
    else:
        # Focal-loss RT-DETR queries have ~30x higher background floor (~0.05) than YOLO (~0.0015);
        # power=2.5 aligns RT-DETR confidence calibration with YOLO inside WBF.
        m_powers = [2.5 if (is_rt and mixed_paradigm) else 1.0 for is_rt in is_rtdetr_list]

    if args.model_conf_thrs:
        assert len(args.model_conf_thrs) == len(models)
        m_conf_thrs = args.model_conf_thrs
    else:
        m_conf_thrs = [0.20 if (is_rt and mixed_paradigm) else args.conf for is_rt in is_rtdetr_list]

    # Per-model views: list of (imgsz, hflip, view_weight)
    views_per_model = []
    for is_rt, nsz in zip(is_rtdetr_list, native_imgsz_list):
        if args.tta:
            if is_rt:
                # RT-DETR uses fixed-grid AIFI positional embeddings and 300 un-NMSed queries:
                # keep clean native single-view to prevent WBF score double-dilution on Focal-Loss queries.
                v = [(nsz, False, 1.0)]
            elif args.tta_scales:
                v = [(s, False, 1.0) for s in args.tta_scales]
                if not args.no_hflip:
                    v.append((nsz, True, 0.85))
            else:
                s_lo = max(640, int(round(nsz * 0.9375 / 32)) * 32)
                s_mid = int(round(nsz * 1.125 / 32)) * 32
                s_hi = int(round(nsz * 1.25 / 32)) * 32
                v = [(s_lo, False, 0.7), (nsz, False, 1.0), (s_mid, False, 1.0), (s_hi, False, 0.7)]
                if not args.no_hflip:
                    v += [(nsz, True, 0.9), (s_mid, True, 0.8)]
        else:
            v = [(nsz, False, 1.0)]
        views_per_model.append(v)

    use_wbf = len(models) > 1 or any(len(v) > 1 for v in views_per_model)
    print(
        f"Loaded {len(models)} model(s) (ch={channels_per_model}, rtdetr={is_rtdetr_list}, "
        f"native_sz={native_imgsz_list}, pow={m_powers}, thr={m_conf_thrs}), WBF={use_wbf} (iou={args.wbf_iou})"
    )

    out_dir = Path(args.out_dir)
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    total_boxes = 0
    empty_files = 0
    needed_ch = set(channels_per_model)

    for idx, ip in enumerate(img_paths):
        loaded = {ch: read_three_modal_image(str(ip), channels=ch) for ch in needed_ch}
        if not use_wbf:
            ch = channels_per_model[0]
            boxes, scores, cls = _predict_single_view(
                models[0],
                loaded[ch],
                native_imgsz_list[0],
                m_conf_thrs[0],
                args.iou,
                args.max_det,
                False,
                args.device,
                pad_stride=args.pad_stride,
                multi_label=True,
                half=use_half,
            )
            if m_powers[0] != 1.0 and len(scores) > 0:
                scores = np.power(np.clip(scores, 0.0, 1.0), m_powers[0]).astype(np.float32)
        else:
            b_list, s_list, l_list, w_list = [], [], [], []
            for m, mw, ch, mp, mthr, mviews in zip(
                models, m_weights, channels_per_model, m_powers, m_conf_thrs, views_per_model
            ):
                vw_sum = sum(vw for _, _, vw in mviews) or 1.0
                for vsz, vflip, vw in mviews:
                    b, s, l = _predict_single_view(
                        m,
                        loaded[ch],
                        vsz,
                        mthr,
                        args.iou,
                        max(args.max_det * 2, 250),
                        vflip,
                        args.device,
                        pad_stride=args.pad_stride,
                        multi_label=True,
                        half=use_half,
                    )
                    if mp != 1.0 and len(s) > 0:
                        s = np.power(np.clip(s, 0.0, 1.0), mp).astype(np.float32)
                    b_list.append(b)
                    s_list.append(s)
                    l_list.append(l)
                    w_list.append(mw * (vw / vw_sum))
            boxes, scores, cls = weighted_boxes_fusion(
                b_list, s_list, l_list, w_list, iou_thr=args.wbf_iou, skip_box_thr=args.conf
            )

        # Sort by descending score and truncate to exact max_det
        lines = []
        if len(scores) > 0:
            order = np.argsort(-scores)[: args.max_det]
            for i in order:
                x1, y1, x2, y2 = boxes[i]
                cx = float(np.clip((x1 + x2) * 0.5, 0.0, 1.0))
                cy = float(np.clip((y1 + y2) * 0.5, 0.0, 1.0))
                bw = float(np.clip(x2 - x1, 0.0, 1.0))
                bh = float(np.clip(y2 - y1, 0.0, 1.0))
                cf = float(np.clip(scores[i], 0.0, 1.0))
                c = int(cls[i])
                if 0 <= c < 12 and bw >= 1e-4 and bh >= 1e-4 and cf >= 1e-5:
                    lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {cf:.6f}")

        if not lines:
            empty_files += 1
        total_boxes += len(lines)
        (labels_dir / f"{ip.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if (idx + 1) % 100 == 0 or (idx + 1) == len(img_paths):
            print(f"Processed {idx + 1}/{len(img_paths)} images (avg boxes={total_boxes / (idx + 1):.1f})", flush=True)

    if not args.no_zip:
        zip_path = out_dir / "results.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for txt_file in sorted(labels_dir.glob("*.txt")):
                zf.write(txt_file, arcname=txt_file.name)
        with zipfile.ZipFile(zip_path, "r") as zf:
            archived = set(zf.namelist())
        expected = {f"{p.stem}.txt" for p in img_paths}
        if archived != expected:
            raise RuntimeError(f"Zip mismatch: missing={len(expected - archived)}, extra={len(archived - expected)}")
        print(f"Verified submission archive: {zip_path} ({len(archived)} files, empty={empty_files}, total_boxes={total_boxes})")

    if args.gt_dir:
        stems = [p.stem for p in img_paths]
        res = evaluate(stems, Path(args.gt_dir), labels_dir, max_det=args.max_det)
        print_report(res)


if __name__ == "__main__":
    main()
