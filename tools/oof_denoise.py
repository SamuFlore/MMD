"""Multi-Paradigm Out-of-Fold (OOF) automated label-noise detection & conservative training-set cleaner.

Strictly competition-compliant:
- Operates ONLY on official Train2000 using strict Out-of-Fold (OOF) predictions
  (each image's predictions come ONLY from models that never saw that image during training).
- NEVER overwrites raw GT labels: writes cleaned labels into a separate directory so
  validation ALWAYS evaluates against unmodified official GT.

Supports BOTH single fused OOF dir (`--oof-dir`) AND multi-paradigm consensus dirs
(`--oof-dirs dir_yolo11 dir_yolo26 dir_rtdetr --oof-weights 1.1 1.3 0.8 --oof-powers 1.0 1.0 2.5 --min-agree 2`).
Requiring >=2 distinct model paradigms to independently agree prevents single-architecture false positives
while cleanly recovering unlabeled objects (~560+ across Train2000) and fixing clear class mislabels.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from predict_mmd import weighted_boxes_fusion

CLASS_NAMES = {
    0: "person", 1: "boat", 2: "animal", 3: "seat", 4: "sign", 5: "bicycle",
    6: "car", 7: "ball", 8: "light", 9: "garbage can", 10: "uav", 11: "tricycle",
}
RARE_CLASSES = {1, 7, 11}  # boat, ball, tricycle: require extra-high certainty before modifying


def xywh_to_xyxy(box: tuple[float, float, float, float]) -> np.ndarray:
    cx, cy, w, h = box
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float64)


def calc_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-12)


def calc_ioa(inner: np.ndarray, outer: np.ndarray) -> float:
    """Intersection over inner box area (guards against adding sub-boxes inside pole+sign GTs)."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a_in = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / max(a_in, 1e-12)


def clamp_xywh(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    x1 = min(max(cx - w * 0.5, 0.0), 1.0)
    y1 = min(max(cy - h * 0.5, 0.0), 1.0)
    x2 = min(max(cx + w * 0.5, 0.0), 1.0)
    y2 = min(max(cy + h * 0.5, 0.0), 1.0)
    nw, nh = x2 - x1, y2 - y1
    if nw <= 1e-4 or nh <= 1e-4:
        return None
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5, nw, nh)


def load_gt(path: Path) -> list[list]:
    boxes = []
    if not path.is_file():
        return boxes
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = ln.strip().split()
        if len(p) >= 5:
            c = int(float(p[0]))
            x, y, w, h = map(float, p[1:5])
            if 0 <= c < 12:
                boxes.append([c, x, y, w, h])
    return boxes


def load_oof(path: Path, power: float = 1.0, min_conf: float = 0.001) -> list[list]:
    preds = []
    if not path.is_file():
        return preds
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = ln.strip().split()
        if len(p) == 6:
            c = int(float(p[0]))
            x, y, w, h, cf = map(float, p[1:6])
            if 0 <= c < 12 and w > 0 and h > 0 and cf >= min_conf:
                cal_cf = float(np.power(min(max(cf, 0.0), 1.0), power)) if power != 1.0 else cf
                preds.append([c, x, y, w, h, cal_cf])
    preds.sort(key=lambda t: t[5], reverse=True)
    return preds


def fuse_multi_paradigm_oof(
    stem: str,
    oof_dirs: list[Path],
    weights: list[float],
    powers: list[float],
    min_confs: list[float],
    wbf_iou: float = 0.65,
    agree_conf: float = 0.35,
    agree_iou: float = 0.55,
) -> list[list]:
    """Return consensus OOF boxes as `[cls, cx, cy, w, h, fused_conf, n_agree]`."""
    per_dir_preds = [load_oof(d / f"{stem}.txt", power=pw, min_conf=mc) for d, pw, mc in zip(oof_dirs, powers, min_confs)]
    if len(oof_dirs) == 1:
        return [[*p, 1] for p in per_dir_preds[0]]

    b_list, s_list, c_list = [], [], []
    for plist in per_dir_preds:
        if not plist:
            b_list.append(np.zeros((0, 4), np.float32))
            s_list.append(np.zeros((0,), np.float32))
            c_list.append(np.zeros((0,), np.int64))
        else:
            b_list.append(np.asarray([xywh_to_xyxy(tuple(p[1:5])) for p in plist], dtype=np.float32))
            s_list.append(np.asarray([p[5] for p in plist], dtype=np.float32))
            c_list.append(np.asarray([p[0] for p in plist], dtype=np.int64))

    boxes, scores, labels = weighted_boxes_fusion(b_list, s_list, c_list, weights, iou_thr=wbf_iou, skip_box_thr=0.01)
    if len(scores) == 0:
        return []

    consensus = []
    order = np.argsort(-scores)
    for i in order:
        x1, y1, x2, y2 = boxes[i]
        cx, cy, bw, bh = float((x1 + x2) * 0.5), float((y1 + y2) * 0.5), float(x2 - x1), float(y2 - y1)
        if bw <= 1e-4 or bh <= 1e-4:
            continue
        cid = int(labels[i])
        cf = float(scores[i])
        fbox = np.array([x1, y1, x2, y2], dtype=np.float64)
        # Count how many distinct paradigms independently agree on this box + class
        n_agree = 0
        for plist in per_dir_preds:
            if any(p[0] == cid and p[5] >= agree_conf and calc_iou(fbox, xywh_to_xyxy(tuple(p[1:5]))) >= agree_iou for p in plist):
                n_agree += 1
        consensus.append([cid, cx, cy, bw, bh, cf, n_agree])
    return consensus


def main():
    parser = argparse.ArgumentParser(description="Clean Train2000 labels conservatively using multi-paradigm OOF consensus.")
    parser.add_argument("--gt-dir", type=str, required=True, help="Raw official Train2000/labels dir (read-only)")
    parser.add_argument("--oof-dir", type=str, default="", help="Single OOF prediction labels dir (legacy)")
    parser.add_argument("--oof-dirs", nargs="*", type=str, default=None, help="Multiple paradigm OOF dirs for consensus cleaning")
    parser.add_argument("--oof-weights", nargs="*", type=float, default=None, help="WBF weights matching --oof-dirs")
    parser.add_argument("--oof-powers", nargs="*", type=float, default=None, help="Confidence power calibration matching --oof-dirs (e.g. 1.0 1.0 2.5)")
    parser.add_argument("--oof-min-confs", nargs="*", type=float, default=None, help="Min raw conf matching --oof-dirs (e.g. 0.001 0.001 0.20)")
    parser.add_argument("--min-agree", type=int, default=2, help="Min distinct paradigms agreeing to relabel or recover missing GT")
    parser.add_argument("--agree-conf", type=float, default=0.35, help="Per-paradigm calibrated conf floor to count as agreeing")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for cleaned training labels")
    parser.add_argument("--stems-file", type=str, default="", help="Optional .txt file listing image paths to process (default: all in --gt-dir)")
    parser.add_argument("--relabel-thr", type=float, default=0.72, help="Min consensus OOF confidence to relabel a mismatched GT box")
    parser.add_argument("--missing-thr", type=float, default=0.62, help="Min consensus OOF confidence to recover an unlabeled object")
    parser.add_argument("--dup-iou", type=float, default=0.85, help="IoU threshold to deduplicate overlapping GT boxes")
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.oof_dirs:
        oof_dirs = [Path(d) for d in args.oof_dirs]
    elif args.oof_dir:
        oof_dirs = [Path(args.oof_dir)]
    else:
        oof_dirs = []

    n_m = len(oof_dirs)
    weights = args.oof_weights if args.oof_weights else [1.0] * n_m
    powers = args.oof_powers if args.oof_powers else [1.0] * n_m
    min_confs = args.oof_min_confs if args.oof_min_confs else [0.001] * n_m
    min_agree = min(args.min_agree, max(n_m, 1))

    if args.stems_file:
        gt_files = [gt_dir / f"{Path(l.strip()).stem}.txt" for l in Path(args.stems_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        gt_files = sorted(gt_dir.glob("*.txt"))

    stats = Counter()
    missing_by_cls = Counter()
    relabel_by_pair = Counter()
    audit_events = []

    for gt_file in gt_files:
        stem = gt_file.stem
        raw_gt = load_gt(gt_file)
        oof_preds = (
            fuse_multi_paradigm_oof(stem, oof_dirs, weights, powers, min_confs, agree_conf=args.agree_conf)
            if oof_dirs
            else []
        )

        # Step 1: Clamp out-of-bounds boxes
        clamped = []
        for c, x, y, w, h in raw_gt:
            if x < 0 or x > 1 or y < 0 or y > 1 or (x - w / 2) < -1e-4 or (x + w / 2) > 1 + 1e-4 or (y - h / 2) < -1e-4 or (y + h / 2) > 1 + 1e-4:
                stats["oob_clamped"] += 1
            res = clamp_xywh(x, y, w, h)
            if res is not None:
                clamped.append([c, *res])

        # Step 2: Deduplicate same-class & resolve conflicting-class duplicate GT boxes (IoU > dup_iou)
        keep = [True] * len(clamped)
        xyxy_gt = [xywh_to_xyxy(tuple(b[1:5])) for b in clamped]
        for i in range(len(clamped)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(clamped)):
                if not keep[j]:
                    continue
                iou = calc_iou(xyxy_gt[i], xyxy_gt[j])
                if iou >= args.dup_iou:
                    if clamped[i][0] == clamped[j][0]:
                        keep[j] = False
                        stats["dup_same_removed"] += 1
                    elif oof_preds:
                        score_i = max((p[5] for p in oof_preds if p[0] == clamped[i][0] and calc_iou(xyxy_gt[i], xywh_to_xyxy(tuple(p[1:5]))) > 0.5), default=0.0)
                        score_j = max((p[5] for p in oof_preds if p[0] == clamped[j][0] and calc_iou(xyxy_gt[j], xywh_to_xyxy(tuple(p[1:5]))) > 0.5), default=0.0)
                        if score_j > score_i + 0.15:
                            keep[i] = False
                            stats["dup_conflict_resolved"] += 1
                            audit_events.append({"img": stem, "type": "dup_conflict", "drop": CLASS_NAMES[clamped[i][0]], "keep": CLASS_NAMES[clamped[j][0]], "scores": [round(score_i, 3), round(score_j, 3)]})
                            break
                        elif score_i > score_j + 0.15:
                            keep[j] = False
                            stats["dup_conflict_resolved"] += 1
                            audit_events.append({"img": stem, "type": "dup_conflict", "drop": CLASS_NAMES[clamped[j][0]], "keep": CLASS_NAMES[clamped[i][0]], "scores": [round(score_j, 3), round(score_i, 3)]})

        cleaned = [b for b, k in zip(clamped, keep) if k]

        # Step 3 & 4: Multi-paradigm consensus relabeling & missing-label recovery
        if oof_preds:
            xyxy_clean = [xywh_to_xyxy(tuple(b[1:5])) for b in cleaned]
            xyxy_oof = [xywh_to_xyxy(tuple(p[1:5])) for p in oof_preds]

            # 3a. Relabel high-confidence class mismatches backed by >= min_agree paradigms
            for idx, b in enumerate(cleaned):
                orig_c = b[0]
                same_cls_conf = max(
                    (oof_preds[k][5] for k in range(len(oof_preds)) if oof_preds[k][0] == orig_c and calc_iou(xyxy_clean[idx], xyxy_oof[k]) >= 0.50),
                    default=0.0,
                )
                if same_cls_conf >= 0.20:
                    continue
                best_other = None
                for k, p in enumerate(oof_preds):
                    if p[0] != orig_c and p[6] >= min_agree and calc_iou(xyxy_clean[idx], xyxy_oof[k]) >= 0.65:
                        if best_other is None or p[5] > best_other[5]:
                            best_other = p
                thr = max(args.relabel_thr, 0.80) if orig_c in RARE_CLASSES else args.relabel_thr
                if best_other is not None and best_other[5] >= thr:
                    b[0] = best_other[0]
                    stats["relabelled"] += 1
                    relabel_by_pair[f"{CLASS_NAMES[orig_c]}->{CLASS_NAMES[best_other[0]]}"] += 1
                    audit_events.append({
                        "img": stem, "type": "relabel", "from": CLASS_NAMES[orig_c],
                        "to": CLASS_NAMES[best_other[0]], "oof_conf": round(best_other[5], 3), "n_agree": int(best_other[6]),
                    })

            # 3b. Recover high-confidence missing annotations backed by >= min_agree paradigms
            added = []
            for k, p in enumerate(oof_preds):
                if p[5] < args.missing_thr:
                    break
                if p[6] < min_agree:
                    continue
                max_gt_iou = max((calc_iou(xyxy_oof[k], gb) for gb in xyxy_clean), default=0.0)
                max_same_ioa = max(
                    (calc_ioa(xyxy_oof[k], gb) for b_gt, gb in zip(cleaned, xyxy_clean) if b_gt[0] == p[0]),
                    default=0.0,
                )
                max_add_iou = max((calc_iou(xyxy_oof[k], xywh_to_xyxy(tuple(ab[1:5]))) for ab in added), default=0.0)
                if max_gt_iou < 0.30 and max_same_ioa < 0.50 and max_add_iou < 0.40:
                    cbox = clamp_xywh(p[1], p[2], p[3], p[4])
                    if cbox is not None:
                        added.append([p[0], *cbox])
                        stats["missing_recovered"] += 1
                        missing_by_cls[CLASS_NAMES[p[0]]] += 1
                        audit_events.append({
                            "img": stem, "type": "missing_recovered",
                            "cls": CLASS_NAMES[p[0]], "oof_conf": round(p[5], 3), "n_agree": int(p[6]),
                            "box": [round(v, 4) for v in cbox],
                        })
            cleaned.extend(added)

        lines = [f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in cleaned]
        (out_dir / gt_file.name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats["files"] += 1
        stats["total_boxes"] += len(cleaned)

    report_path = out_dir.parent / f"{out_dir.name}_audit.json"
    report_path.write_text(
        json.dumps(
            {
                "stats": dict(stats),
                "missing_by_cls": dict(missing_by_cls),
                "relabel_by_pair": dict(relabel_by_pair),
                "events": audit_events[:1000],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("OOF Denoise Summary:", dict(stats))
    print("Missing recovered by class:", dict(missing_by_cls))
    print("Relabels by pair:", dict(relabel_by_pair))
    print(f"Audit report saved to {report_path}")


if __name__ == "__main__":
    main()
