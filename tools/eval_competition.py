"""Exact competition mAP@50-95 evaluator matching official submission constraints.

Evaluates a prediction folder (or results.zip) containing YOLO-format predictions:
    [class_id norm_cx norm_cy norm_w norm_h confidence]
against ground-truth labels for a given validation image list or label folder.

Enforces competition rules:
- Every image evaluated; missing prediction files treated as 0 detections.
- Max 100 detections per image (truncated by descending confidence).
- Invalid class IDs, NaN/Inf, out-of-range coords, or missing confidence dropped.
- Computes IoU 0.50:0.05:0.95 AP per class (both COCO 101-point and exact all-point)
  and macro-averages across all 12 classes.
"""

from __future__ import annotations

import argparse
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

CLASS_NAMES = {
    0: "person",
    1: "boat",
    2: "animal",
    3: "seat",
    4: "sign",
    5: "bicycle",
    6: "car",
    7: "ball",
    8: "light",
    9: "garbage can",
    10: "uav",
    11: "tricycle",
}
NUM_CLASSES = 12
IOU_THRS = np.linspace(0.50, 0.95, 10)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float64)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    out[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    out[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    out[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return out


def box_iou_matrix(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Compute IoU matrix between b1 (N, 4 xyxy) and b2 (M, 4 xyxy)."""
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float64)
    ix1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    iy1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    ix2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    iy2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    area2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def parse_gt_text(text: str) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            c = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        if 0 <= c < NUM_CLASSES and w > 0 and h > 0:
            out.append((c, x, y, w, h))
    return out


def parse_pred_text(text: str, max_det: int = 100) -> list[tuple[int, float, float, float, float, float]]:
    preds = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 6:
            continue
        try:
            c_f = float(parts[0])
            c = int(c_f)
            if c != c_f:
                continue
            x, y, w, h, conf = map(float, parts[1:6])
        except ValueError:
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h, conf)):
            continue
        if not (0 <= c < NUM_CLASSES):
            continue
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            continue
        if not (0.0 <= conf <= 1.0):
            continue
        preds.append((c, x, y, w, h, conf))
    preds.sort(key=lambda t: t[5], reverse=True)
    return preds[:max_det]


def compute_ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def compute_ap_all(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(
    stems: list[str],
    gt_dir: Path,
    pred_source: Path,
    max_det: int = 100,
) -> dict:
    # Load predictions from directory or zip
    pred_texts: dict[str, str] = {}
    if pred_source.is_file() and pred_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(pred_source, "r") as zf:
            for name in zf.namelist():
                if name.endswith(".txt"):
                    pred_texts[Path(name).stem] = zf.read(name).decode("utf-8", errors="ignore")
    elif pred_source.is_dir():
        for p in pred_source.glob("*.txt"):
            pred_texts[p.stem] = p.read_text(encoding="utf-8", errors="ignore")
    else:
        raise FileNotFoundError(f"Invalid prediction source: {pred_source}")

    # Organize GTs and predictions per class
    gt_by_cls_img: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    gt_count = np.zeros(NUM_CLASSES, dtype=np.int64)
    preds_by_cls: dict[int, list[tuple[str, float, np.ndarray]]] = defaultdict(list)

    for stem in stems:
        gt_path = gt_dir / f"{stem}.txt"
        gts = parse_gt_text(gt_path.read_text(encoding="utf-8", errors="ignore")) if gt_path.is_file() else []
        by_c = defaultdict(list)
        for c, x, y, w, h in gts:
            by_c[c].append([x, y, w, h])
            gt_count[c] += 1
        for c, boxes in by_c.items():
            gt_by_cls_img[c][stem] = xywh_to_xyxy(np.array(boxes, dtype=np.float64))

        preds = parse_pred_text(pred_texts.get(stem, ""), max_det=max_det)
        for c, x, y, w, h, conf in preds:
            preds_by_cls[c].append((stem, conf, xywh_to_xyxy(np.array([[x, y, w, h]], dtype=np.float64))[0]))

    ap101_mat = np.zeros((NUM_CLASSES, len(IOU_THRS)), dtype=np.float64)
    apall_mat = np.zeros((NUM_CLASSES, len(IOU_THRS)), dtype=np.float64)
    pred_count = np.zeros(NUM_CLASSES, dtype=np.int64)

    for c in range(NUM_CLASSES):
        c_preds = preds_by_cls[c]
        pred_count[c] = len(c_preds)
        n_gt = int(gt_count[c])
        if n_gt == 0 or len(c_preds) == 0:
            continue

        # Sort predictions by confidence descending
        c_preds.sort(key=lambda t: t[1], reverse=True)
        n_p = len(c_preds)
        tp = np.zeros((n_p, len(IOU_THRS)), dtype=np.float64)

        # Track matched GTs per image per IoU threshold
        matched: dict[str, np.ndarray] = {
            stem: np.zeros((len(boxes), len(IOU_THRS)), dtype=bool)
            for stem, boxes in gt_by_cls_img[c].items()
        }

        for i, (stem, _conf, pbox) in enumerate(c_preds):
            gboxes = gt_by_cls_img[c].get(stem)
            if gboxes is None or len(gboxes) == 0:
                continue
            ious = box_iou_matrix(pbox[None, :], gboxes)[0]
            # Standard COCO greedy matching per IoU threshold
            order = np.argsort(-ious)
            for t_idx, thr in enumerate(IOU_THRS):
                for g_idx in order:
                    if ious[g_idx] < thr:
                        break
                    if not matched[stem][g_idx, t_idx]:
                        matched[stem][g_idx, t_idx] = True
                        tp[i, t_idx] = 1.0
                        break

        tp_cum = np.cumsum(tp, axis=0)
        fp_cum = np.cumsum(1.0 - tp, axis=0)
        rec = tp_cum / (n_gt + 1e-16)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-16)

        for t_idx in range(len(IOU_THRS)):
            ap101_mat[c, t_idx] = compute_ap_101(rec[:, t_idx], prec[:, t_idx])
            apall_mat[c, t_idx] = compute_ap_all(rec[:, t_idx], prec[:, t_idx])

    present = gt_count > 0
    return {
        "gt_count": gt_count,
        "pred_count": pred_count,
        "ap101_mat": ap101_mat,
        "apall_mat": apall_mat,
        "map50_101": float(ap101_mat[present, 0].mean()) if present.any() else 0.0,
        "map75_101": float(ap101_mat[present, 5].mean()) if present.any() else 0.0,
        "map50_95_101": float(ap101_mat[present].mean()) if present.any() else 0.0,
        "map50_all": float(apall_mat[present, 0].mean()) if present.any() else 0.0,
        "map50_95_all": float(apall_mat[present].mean()) if present.any() else 0.0,
    }


def print_report(res: dict) -> None:
    print(f"{'ID':>2} {'Class':<13} {'GT':>5} {'Pred':>6} {'AP50':>7} {'AP75':>7} {'AP50-95(101)':>12} {'AP50-95(all)':>12}")
    print("-" * 72)
    for c in range(NUM_CLASSES):
        ap50 = res["ap101_mat"][c, 0]
        ap75 = res["ap101_mat"][c, 5]
        ap101 = res["ap101_mat"][c].mean()
        apall = res["apall_mat"][c].mean()
        print(
            f"{c:>2} {CLASS_NAMES[c]:<13} {res['gt_count'][c]:>5d} {res['pred_count'][c]:>6d} "
            f"{ap50:>7.4f} {ap75:>7.4f} {ap101:>12.4f} {apall:>12.4f}"
        )
    print("-" * 72)
    print(
        f"OVERALL (max_det=100): mAP@50={res['map50_101']:.4f} | mAP@75={res['map75_101']:.4f} | "
        f"mAP@50-95 (COCO-101)={res['map50_95_101']:.4f} | mAP@50-95 (exact)={res['map50_95_all']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate competition-format predictions.")
    parser.add_argument("--val-list", type=str, required=True, help="Path to val image list (.txt)")
    parser.add_argument("--gt-dir", type=str, required=True, help="Path to GT labels directory")
    parser.add_argument("--pred", type=str, required=True, help="Prediction labels dir or results.zip")
    parser.add_argument("--max-det", type=int, default=100)
    args = parser.parse_args()

    stems = [Path(line.strip()).stem for line in Path(args.val_list).read_text(encoding="utf-8").splitlines() if line.strip()]
    res = evaluate(stems, Path(args.gt_dir), Path(args.pred), max_det=args.max_det)
    print_report(res)


if __name__ == "__main__":
    main()
