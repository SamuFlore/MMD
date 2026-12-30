import zipfile
from pathlib import Path

from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset

from multimodal_config import DATA_CONFIG, DEVICE, TEST_NAME, TEST_PROJECT, WEIGHTS


def main():
    """Predict on the configured test images and package competition-compliant results.zip."""
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {WEIGHTS}. Complete training first.")
    data = check_det_dataset(str(DATA_CONFIG), autodownload=False)
    source = Path(data.get("test") or data["val"])
    test_imgs = sorted(p for p in source.iterdir() if p.is_file() and p.suffix[1:].lower() in IMG_FORMATS)

    output_dir = TEST_PROJECT / TEST_NAME
    if output_dir.exists():
        idx = 2
        while (TEST_PROJECT / f"{TEST_NAME}{idx}").exists():
            idx += 1
        output_dir = TEST_PROJECT / f"{TEST_NAME}{idx}"
    labels_dir = output_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS))
    total_boxes = 0
    empty_files = 0
    for r in model(
        source=str(source),
        stream=True,
        imgsz=1024,
        device=DEVICE,
        save=False,
        visualize=False,
        save_txt=False,
        conf=0.001,
        max_det=100,
        verbose=False,
    ):
        stem = Path(r.path).stem
        lines = []
        if r.boxes is not None and len(r.boxes) > 0:
            cls_list = r.boxes.cls.cpu().tolist()
            xywhn_list = r.boxes.xywhn.cpu().tolist()
            conf_list = r.boxes.conf.cpu().tolist()
            order = sorted(range(len(conf_list)), key=lambda i: conf_list[i], reverse=True)[:100]
            for idx in order:
                c = int(cls_list[idx])
                x, y, w, h = xywhn_list[idx]
                cf = float(conf_list[idx])
                x = min(max(x, 0.0), 1.0)
                y = min(max(y, 0.0), 1.0)
                w = min(max(w, 0.0), 1.0)
                h = min(max(h, 0.0), 1.0)
                cf = min(max(cf, 0.0), 1.0)
                lines.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {cf:.6f}")
        if not lines:
            empty_files += 1
        total_boxes += len(lines)
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # Ensure every test image has a corresponding .txt file (empty if no detections)
    for img_path in test_imgs:
        txt_path = labels_dir / f"{img_path.stem}.txt"
        if not txt_path.exists():
            txt_path.write_text("", encoding="utf-8")
            empty_files += 1

    zip_path = output_dir / "results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for txt_file in sorted(labels_dir.glob("*.txt")):
            zf.write(txt_file, arcname=txt_file.name)

    with zipfile.ZipFile(zip_path, "r") as zf:
        archived = set(zf.namelist())
    expected = {f"{p.stem}.txt" for p in test_imgs}
    missing = expected - archived
    extra = archived - expected
    if missing or extra:
        raise RuntimeError(f"Submission zip mismatch: missing={len(missing)}, extra={len(extra)}")

    print(f"Archive created: {zip_path}")
    print(f"Verified {len(archived)}/{len(expected)} txt files (empty={empty_files}, total_boxes={total_boxes})")


if __name__ == "__main__":
    main()
