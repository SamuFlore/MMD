"""Build and materialize deterministic Stratified Group 5-Fold splits for Train2000.

Grouping prevents video-sequence leakage across train/val folds:
- `shuming_<seq>_<frame>` -> `shuming_<seq>`
- `hehe_<seq>_...` -> `hehe_<seq>`
- `<a_b>_suppl_<frame>` / `<a_b>_<frame>` -> `<a_b>`
- pure 6-digit / 8-digit frame numbers -> 20-frame temporal buckets

Stratification assigns groups greedily from rarest classes first (tricycle, ball,
boat, uav, garbage can, ...) so every fold has balanced rare-class representation.
Paths are materialized with `os.path.abspath` (never `.resolve()`) so symlinked
image trees stay strictly inside the user's own workspace directory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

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
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def get_group_id(stem: str) -> str:
    """Assign a video-sequence group ID to prevent temporal leakage between folds."""
    if stem.startswith("shuming_"):
        parts = stem.split("_")
        return f"shuming_{parts[1]}" if len(parts) >= 2 else "shuming"
    if stem.startswith("hehe_"):
        parts = stem.split("_")
        # e.g. hehe_186_000002_028_00000050 -> hehe_000002_028; hehe_10_00000044 -> hehe_10
        if len(parts) >= 5 and parts[2].isdigit() and parts[3].isdigit():
            return f"hehe_{parts[2]}_{parts[3]}"
        return f"hehe_{parts[1]}" if len(parts) >= 2 else "hehe"
    if "_" in stem:
        # Merge `<seq>_suppl_<frame>` and `<seq>_<frame>` into `<seq>`
        cleaned = re.sub(r"_suppl(?=_|$)", "", stem)
        parts = cleaned.split("_")
        return "_".join(parts[:-1]) if len(parts) >= 2 else cleaned
    if stem.isdigit():
        # Cluster consecutive numeric frame IDs into 20-frame buckets
        bucket = int(stem) // 20
        return f"digits{len(stem)}_{bucket}"
    return f"other_{stem}"


def load_label_class_counts(label_path: Path) -> Counter:
    counts = Counter()
    if not label_path.is_file():
        return counts
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cid = int(float(parts[0]))
            if 0 <= cid < len(CLASS_NAMES):
                counts[cid] += 1
    return counts


def build_manifest(data_root: Path, n_folds: int = 5, seed: int = 42) -> dict:
    vis_dir = data_root / "visible"
    lbl_dir = data_root / "labels"
    files = sorted(p.name for p in vis_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise FileNotFoundError(f"No images found in {vis_dir}")

    # Aggregate images and class box counts per group
    group_files: dict[str, list[str]] = defaultdict(list)
    group_cls: dict[str, Counter] = defaultdict(Counter)
    total_cls = Counter()

    for fname in files:
        stem = Path(fname).stem
        gid = get_group_id(stem)
        group_files[gid].append(fname)
        c = load_label_class_counts(lbl_dir / f"{stem}.txt")
        group_cls[gid].update(c)
        total_cls.update(c)

    # Order classes from rarest to most frequent
    rare_order = [cid for cid, _ in sorted(total_cls.items(), key=lambda kv: (kv[1], kv[0]))]

    # Greedy multi-label stratified group assignment
    fold_cls = [Counter() for _ in range(n_folds)]
    fold_imgs = [0 for _ in range(n_folds)]
    group_to_fold: dict[str, int] = {}

    unassigned = set(group_files.keys())

    # Pass 1: assign groups containing rarer classes first (largest count in that class first)
    for cid in rare_order:
        cand = [g for g in unassigned if group_cls[g][cid] > 0]
        # Sort deterministically: largest count of this rare class, then larger group, then gid
        cand.sort(key=lambda g: (-group_cls[g][cid], -len(group_files[g]), g))
        for g in cand:
            # Choose fold minimizing (current count of cid, total images, secondary rare-class imbalance)
            best_f = min(
                range(n_folds),
                key=lambda f: (
                    fold_cls[f][cid],
                    fold_imgs[f],
                    sum(fold_cls[f][c] / max(1, total_cls[c]) for c in group_cls[g]),
                    f,
                ),
            )
            group_to_fold[g] = best_f
            fold_cls[best_f].update(group_cls[g])
            fold_imgs[best_f] += len(group_files[g])
            unassigned.remove(g)

    # Pass 2: any empty-label groups remaining
    for g in sorted(unassigned, key=lambda g: (-len(group_files[g]), g)):
        best_f = min(range(n_folds), key=lambda f: (fold_imgs[f], f))
        group_to_fold[g] = best_f
        fold_imgs[best_f] += len(group_files[g])

    file_to_fold = {}
    for g, fidx in group_to_fold.items():
        for fname in group_files[g]:
            file_to_fold[fname] = fidx

    manifest = {
        "n_folds": n_folds,
        "seed": seed,
        "total_images": len(files),
        "total_groups": len(group_files),
        "files": [{"filename": fn, "group": get_group_id(Path(fn).stem), "fold": file_to_fold[fn]} for fn in files],
    }
    return manifest


def materialize_splits(
    manifest: dict,
    data_root: Path,
    out_dir: Path,
    channels_list: tuple[int, ...] = (7, 9),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use abspath (NOT resolve!) so symlinks remain inside data_root
    vis_root = os.path.abspath(str(data_root / "visible"))
    n_folds = manifest["n_folds"]

    for fold in range(n_folds):
        train_paths = []
        val_paths = []
        for entry in manifest["files"]:
            full_path = os.path.join(vis_root, entry["filename"])
            if entry["fold"] == fold:
                val_paths.append(full_path)
            else:
                train_paths.append(full_path)

        tr_txt = out_dir / f"fold{fold}_train.txt"
        va_txt = out_dir / f"fold{fold}_val.txt"
        tr_txt.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
        va_txt.write_text("\n".join(val_paths) + "\n", encoding="utf-8")

        for ch in channels_list:
            cfg = {
                "path": ".",
                "train": os.path.abspath(str(tr_txt)),
                "val": os.path.abspath(str(va_txt)),
                "test": "",
                "channels": ch,
                "names": CLASS_NAMES,
            }
            yaml_path = out_dir / f"fold{fold}_ch{ch}.yaml"
            yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def print_summary(manifest: dict, data_root: Path) -> None:
    n_folds = manifest["n_folds"]
    lbl_dir = data_root / "labels"
    fold_imgs = Counter()
    fold_cls = [Counter() for _ in range(n_folds)]
    fold_groups = [set() for _ in range(n_folds)]

    for entry in manifest["files"]:
        f = entry["fold"]
        fold_imgs[f] += 1
        fold_groups[f].add(entry["group"])
        c = load_label_class_counts(lbl_dir / f"{Path(entry['filename']).stem}.txt")
        fold_cls[f].update(c)

    # Verify zero group overlap
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            inter = fold_groups[i] & fold_groups[j]
            assert not inter, f"Group leakage between fold {i} and {j}: {inter}"

    print(f"Stratified Group {n_folds}-Fold Summary (total={manifest['total_images']} imgs, {manifest['total_groups']} groups):")
    header = f"{'Class':<14}" + "".join(f"{'F'+str(f):>6}" for f in range(n_folds)) + f"{'Total':>7}"
    print(header)
    print("-" * len(header))
    print(f"{'IMAGES':<14}" + "".join(f"{fold_imgs[f]:>6}" for f in range(n_folds)) + f"{sum(fold_imgs.values()):>7}")
    for cid in range(len(CLASS_NAMES)):
        row_vals = [fold_cls[f][cid] for f in range(n_folds)]
        print(f"{cid:>2}:{CLASS_NAMES[cid]:<11}" + "".join(f"{v:>6}" for v in row_vals) + f"{sum(row_vals):>7}")


def main():
    parser = argparse.ArgumentParser(description="Build/materialize Stratified Group 5-Fold splits.")
    parser.add_argument("--data-root", type=str, default="data/Train2000", help="Path to Train2000 directory")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="ultralytics/cfg/datasets/splits_5fold",
        help="Directory for manifest, txt lists, and yaml files",
    )
    parser.add_argument("--manifest", type=str, default="", help="Existing manifest.json to materialize without rebuilding")
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    data_root = Path(os.path.abspath(args.data_root))
    out_dir = Path(os.path.abspath(args.out_dir))
    manifest_path = Path(args.manifest) if args.manifest else out_dir / "folds_manifest.json"

    if args.manifest and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Loaded existing manifest: {manifest_path}")
    else:
        manifest = build_manifest(data_root, n_folds=args.n_folds)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved new manifest: {manifest_path}")

    materialize_splits(manifest, data_root, out_dir, channels_list=(7, 9))
    print_summary(manifest, data_root)
    print(f"Materialized fold0..fold{manifest['n_folds']-1} lists and YAML files in {out_dir}")


if __name__ == "__main__":
    main()
