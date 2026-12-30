"""Fast offline WBF ensemble fusion from pre-cached per-model TTA prediction folders.

Produces a competition-compliant `results.zip` with strict 1,000/1,000 verification,
exact RT-DETR confidence calibration, and per-class statistics audit.
"""

from __future__ import annotations

import argparse
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_competition import CLASS_NAMES, parse_pred_text, xywh_to_xyxy
from predict_mmd import weighted_boxes_fusion


def load_cache_dir(
    cache_dir: Path,
    stems: list[str],
    power: float = 1.0,
    conf_thr: float = 0.001,
    max_det: int = 250,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lbl_dir = cache_dir / "labels" if (cache_dir / "labels").is_dir() else cache_dir
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for s in stems:
        p = lbl_dir / f"{s}.txt"
        preds = parse_pred_text(p.read_text(encoding="utf-8") if p.is_file() else "", max_det=max_det)
        if not preds:
            out[s] = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64))
            continue
        arr = np.array(preds, dtype=np.float32)
        arr = arr[arr[:, 5] >= conf_thr]
        if len(arr) == 0:
            out[s] = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64))
            continue
        boxes = xywh_to_xyxy(arr[:, 1:5]).astype(np.float32)
        scores = np.power(np.clip(arr[:, 5], 0.0, 1.0), power).astype(np.float32) if power != 1.0 else arr[:, 5]
        labels = arr[:, 0].astype(np.int64)
        out[s] = (boxes, scores.astype(np.float32), labels)
    return out


def fuse_and_package(
    model_specs: list[tuple[str, Path, float, float, float]],
    stems: list[str],
    out_dir: Path,
    wbf_iou: float = 0.77,
    skip_box_thr: float = 0.001,
    max_det: int = 100,
) -> Path:
    loaded = []
    weights = []
    for name, cdir, w, pw, thr in model_specs:
        print(f"  Loading {name:18s} | w={w:.2f} pow={pw:.2f} thr={thr:.3f} <- {cdir}")
        loaded.append(load_cache_dir(cdir, stems, power=pw, conf_thr=thr, max_det=250))
        weights.append(w)

    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    cls_all = Counter()
    cls_hi = Counter()
    total_boxes = 0
    empty_files = 0
    bad_lines = 0
    max_b = 0
    min_wh = 1.0

    for s in stems:
        bl, sl, ll = zip(*[m[s] for m in loaded])
        fb, fs, fl = weighted_boxes_fusion(
            list(bl), list(sl), list(ll), weights=weights, iou_thr=wbf_iou, skip_box_thr=skip_box_thr
        )
        lines = []
        if len(fs) > 0:
            order = np.argsort(-fs)[:max_det]
            for i in order:
                x1, y1, x2, y2 = fb[i]
                cx = float(np.clip((x1 + x2) * 0.5, 0.0, 1.0))
                cy = float(np.clip((y1 + y2) * 0.5, 0.0, 1.0))
                bw = float(np.clip(x2 - x1, 0.0, 1.0))
                bh = float(np.clip(y2 - y1, 0.0, 1.0))
                cf = float(np.clip(fs[i], 0.0, 1.0))
                c = int(fl[i])
                if not (0 <= c < 12 and bw >= 1e-4 and bh >= 1e-4 and cf >= 1e-5 and all(math.isfinite(v) for v in (cx, cy, bw, bh, cf))):
                    continue
                min_wh = min(min_wh, bw, bh)
                cls_all[c] += 1
                if cf >= 0.25:
                    cls_hi[c] += 1
                lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {cf:.6f}")

        if not lines:
            empty_files += 1
        max_b = max(max_b, len(lines))
        total_boxes += len(lines)
        (labels_dir / f"{s}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    zip_path = out_dir / "results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for s in sorted(stems):
            zf.write(labels_dir / f"{s}.txt", arcname=f"{s}.txt")

    # Strict independent zip re-read audit
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == len(stems), f"Expected {len(stems)} files, got {len(names)}"
        for n in names:
            for line in zf.read(n).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 6:
                    bad_lines += 1
                    continue
                c = int(parts[0])
                x, y, w, h, cf = map(float, parts[1:])
                if not (0 <= c < 12 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1 and 0 <= cf <= 1):
                    bad_lines += 1

    assert bad_lines == 0, f"Found {bad_lines} bad lines!"
    assert max_b <= max_det, f"max_b={max_b} > {max_det}"
    print(
        f"\n[VERIFIED] {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB) | "
        f"files={len(stems)} | empty={empty_files} | max_boxes={max_b} | total={total_boxes} | "
        f"bad_lines={bad_lines} | min_wh={min_wh:.6f}"
    )
    for c in range(12):
        print(f"  {c:2d} {CLASS_NAMES[c]:<12s}: total={cls_all[c]:6d} | conf>=0.25: {cls_hi[c]:5d}")
    return zip_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", required=True)
    p.add_argument("--test-vis-dir", default=str(ROOT / "data/Test1000/visible"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--wbf-iou", type=float, default=0.72)
    p.add_argument("--preset", choices=["v1_10model", "tuned_v2_8model"], default="tuned_v2_8model")
    args = p.parse_args()

    croot = Path(args.cache_root)
    stems = sorted(p.stem for p in Path(args.test_vis_dir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    print(f"Found {len(stems)} Test1000 stems. Preset={args.preset} (wbf_iou={args.wbf_iou})...")

    if args.preset == "v1_10model":
        specs = [
            ("v2_y26l_f0",      croot / "v2_y26l_f0",      1.2, 1.0, 0.001),
            ("v2_y26l_f1",      croot / "v2_y26l_f1",      1.8, 1.0, 0.001),
            ("v2_y26l_f2",      croot / "v2_y26l_f2",      1.8, 1.0, 0.001),
            ("v2_y26l_f3",      croot / "v2_y26l_f3",      1.8, 1.0, 0.001),
            ("v2_y26l_f4",      croot / "v2_y26l_f4",      1.8, 1.0, 0.001),
            ("v2_y11l_f0_1280", croot / "v2_y11l_f0_1280", 1.0, 1.0, 0.001),
            ("fast_c_rtdetr_f0", croot / "fast_c_rtdetr_f0", 1.1, 2.5, 0.20),
            ("fast_a_f0",       croot / "fast_a_f0",       0.6, 1.0, 0.001),
            ("fast_b_f0",       croot / "fast_b_f0",       0.5, 1.0, 0.001),
            ("e1_p2_f0",        croot / "e1_p2_f0",        0.4, 1.0, 0.001),
        ]
    else:
        # Tuned v2: fixes RT-DETR 2-view double-dilution bug (clean single-view 0.3802),
        # removes weak/redundant Phase-1 E1 & Fast-B v1, 85.2% BiCMGFuse-v2 weight, balanced 5-fold symmetry.
        specs = [
            ("v2_y26l_f0",             croot / "v2_y26l_f0",             1.5, 1.0, 0.001),
            ("v2_y26l_f1",             croot / "v2_y26l_f1",             1.8, 1.0, 0.001),
            ("v2_y26l_f2",             croot / "v2_y26l_f2",             1.8, 1.0, 0.001),
            ("v2_y26l_f3",             croot / "v2_y26l_f3",             1.8, 1.0, 0.001),
            ("v2_y26l_f4",             croot / "v2_y26l_f4",             1.8, 1.0, 0.001),
            ("v2_y11l_f0_1280",        croot / "v2_y11l_f0_1280",        1.1, 1.0, 0.001),
            ("fast_a_f0",              croot / "fast_a_f0",              0.5, 1.0, 0.001),
            ("fast_c_rtdetr_f0_single", croot / "fast_c_rtdetr_f0_single", 1.2, 2.5, 0.20),
        ]
    fuse_and_package(specs, stems, Path(args.out_dir), wbf_iou=args.wbf_iou)


if __name__ == "__main__":
    main()
