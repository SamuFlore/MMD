"""Modality-noise-robust augmentations and 3-modal rare-class Copy-Paste for 9-channel RGB+IR+Depth3."""

from __future__ import annotations

import os
import random
from typing import Any

import cv2
import numpy as np

from ultralytics.utils.instance import Instances


class MultimodalNoiseAug:
    """Simulate real-world multimodal sensor degradation, parallax, and missing modalities.

    Expects 9-channel uint8 image:
        0:3 = Visible (BGR)
        3:6 = Infrared (BGR, 0 = invalid homography border)
        6:9 = Depth3 ([inv_lin, inv_log, valid_mask], 0 = missing/hole)
    """

    def __init__(
        self,
        p_ir_shift: float = 0.35,
        max_ir_shift: int = 10,
        p_ir_gain: float = 0.50,
        p_depth_noise: float = 0.35,
        p_drop_ir: float = 0.10,
        p_drop_depth: float = 0.10,
        p_degrade_rgb: float = 0.14,
        p_drop_rgb: float = 0.0,
    ):
        self.p_ir_shift = p_ir_shift
        self.max_ir_shift = max_ir_shift
        self.p_ir_gain = p_ir_gain
        self.p_depth_noise = p_depth_noise
        self.p_drop_ir = p_drop_ir
        self.p_drop_depth = p_drop_depth
        self.p_degrade_rgb = p_degrade_rgb
        self.p_drop_rgb = p_drop_rgb

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels["img"]
        if img.ndim != 3 or img.shape[2] != 9:
            return labels

        # Ensure writable copy
        if not img.flags.writeable:
            img = img.copy()

        h, w = img.shape[:2]

        # 1. Mutual-exclusion modality dropout / visual degradation (never drop all 3)
        r = random.random()
        ir_dropped = False
        depth_dropped = False
        has_aux = bool((img[..., 3:6].max() > 5) or (img[..., 8].max() > 127))
        if has_aux and r < self.p_drop_rgb:
            # Full RGB dropout: forces the Aux IR+Depth stream to detect targets independently!
            img[..., 0:3] = 0
        elif r < self.p_drop_rgb + self.p_drop_ir:
            img[..., 3:6] = 0
            ir_dropped = True
        elif r < self.p_drop_rgb + self.p_drop_ir + self.p_drop_depth:
            img[..., 6:9] = 0
            depth_dropped = True
        elif r < self.p_drop_rgb + self.p_drop_ir + self.p_drop_depth + self.p_degrade_rgb:
            # Simulate severe night/backlit/haze/blur on RGB so model relies on IR + Depth
            mode = random.random()
            rgb = img[..., 0:3].astype(np.float32)
            if mode < 0.45:
                # Heavy low-light darkening + sensor noise
                gain = random.uniform(0.18, 0.48)
                noise_std = random.uniform(3.0, 12.0)
                rgb = rgb * gain + np.random.normal(0.0, noise_std, rgb.shape).astype(np.float32)
            elif mode < 0.75:
                # Haze / glare washout
                alpha = random.uniform(0.35, 0.65)
                veiling = random.uniform(160.0, 235.0)
                rgb = rgb * (1.0 - alpha) + veiling * alpha
            else:
                # Strong motion/defocus blur
                k = random.choice([5, 7, 9])
                rgb = cv2.GaussianBlur(rgb, (k, k), 0)
            img[..., 0:3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)

        # 2. IR parallax jitter (simulates ZED <-> InfiRay baseline offset)
        if not ir_dropped and random.random() < self.p_ir_shift and self.max_ir_shift > 0:
            dx = random.randint(-self.max_ir_shift, self.max_ir_shift)
            dy = random.randint(-self.max_ir_shift, self.max_ir_shift)
            if dx != 0 or dy != 0:
                M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
                img[..., 3:6] = cv2.warpAffine(
                    img[..., 3:6], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
                )

        # 3. IR thermal gain/offset jitter (applied only to valid non-border IR pixels)
        if not ir_dropped and random.random() < self.p_ir_gain:
            ir = img[..., 3:6]
            valid_ir = ir.max(axis=2, keepdims=True) > 2
            scale = random.uniform(0.85, 1.15)
            bias = random.uniform(-14.0, 14.0)
            ir_f = np.clip(ir.astype(np.float32) * scale + bias, 1.0, 255.0).astype(np.uint8)
            img[..., 3:6] = np.where(valid_ir, ir_f, ir)

        # 4. Depth stereo holes + slight scale jitter
        if not depth_dropped and random.random() < self.p_depth_noise:
            d = img[..., 6:9]
            valid_d = d[..., 2:3] > 127
            scale = random.uniform(0.92, 1.08)
            d_val = np.clip(d[..., 0:2].astype(np.float32) * scale, 1.0, 255.0).astype(np.uint8)
            d[..., 0:2] = np.where(valid_d, d_val, d[..., 0:2])
            # Random stereo-hole rectangular patches
            n_holes = random.randint(1, 3)
            for _ in range(n_holes):
                hh = random.randint(max(8, h // 24), max(16, h // 7))
                ww = random.randint(max(8, w // 24), max(16, w // 7))
                y0 = random.randint(0, max(0, h - hh))
                x0 = random.randint(0, max(0, w - ww))
                d[y0 : y0 + hh, x0 : x0 + ww, :] = 0
            img[..., 6:9] = d

        labels["img"] = img
        return labels


class MultimodalRareCopyPaste:
    """Synchronized 9-channel rare-class instance Copy-Paste from the current training fold only.

    Extracts crops strictly from `dataset.labels` (training fold) to prevent any validation leakage.
    Pastes 1-3 rare-class instances synchronously across RGB, IR, and Depth3 with soft edge blending.
    """

    # Inverse-frequency emphasis for long-tail & hard small classes
    DEFAULT_CLASS_WEIGHTS = {
        11: 6.0,  # tricycle (25 boxes)
        7: 5.0,   # ball (89 boxes)
        1: 4.0,   # boat (135 boxes)
        10: 3.0,  # uav (204 boxes)
        9: 2.5,   # garbage can (282 boxes)
        5: 1.5,   # bicycle (666 boxes)
        4: 1.2,   # sign (809 boxes)
    }

    def __init__(
        self,
        dataset: Any,
        p: float = 0.55,
        max_paste: int = 3,
        class_weights: dict[int, float] | None = None,
    ):
        self.dataset = dataset
        self.p = p
        self.max_paste = max_paste
        self.class_weights = class_weights or self.DEFAULT_CLASS_WEIGHTS
        self.bank: list[tuple[int, int, np.ndarray]] = []  # (img_idx, cls_id, xywh_norm)
        self.weights: np.ndarray = np.zeros(0, dtype=np.float64)
        self._build_bank()

    def _build_bank(self) -> None:
        items = []
        raw_w = []
        for idx, lb in enumerate(self.dataset.labels):
            cls_arr = lb.get("cls")
            box_arr = lb.get("bboxes")
            if cls_arr is None or box_arr is None or len(cls_arr) == 0:
                continue
            for c_row, box in zip(cls_arr, box_arr):
                cid = int(c_row[0])
                if cid in self.class_weights:
                    bw, bh = float(box[2]), float(box[3])
                    # Include tiny objects (e.g. ping-pong ball ~10px -> 0.005) and large tricycles (<0.65 area)
                    if bw > 0.003 and bh > 0.003 and (bw * bh) < 0.65:
                        items.append((idx, cid, box.astype(np.float32).copy()))
                        raw_w.append(self.class_weights[cid])
        if items:
            # Normalize per-class total probability proportional to class_weights
            cls_counts = {}
            for _, cid, _ in items:
                cls_counts[cid] = cls_counts.get(cid, 0) + 1
            w_arr = np.array([self.class_weights[cid] / cls_counts[cid] for _, cid, _ in items], dtype=np.float64)
            self.bank = items
            self.weights = w_arr / w_arr.sum()

    @staticmethod
    def _max_iou(box: tuple[float, float, float, float], existing: np.ndarray) -> float:
        if len(existing) == 0:
            return 0.0
        x1, y1, x2, y2 = box
        ix1 = np.maximum(x1, existing[:, 0])
        iy1 = np.maximum(y1, existing[:, 1])
        ix2 = np.minimum(x2, existing[:, 2])
        iy2 = np.minimum(y2, existing[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area2 = np.maximum(0.0, existing[:, 2] - existing[:, 0]) * np.maximum(0.0, existing[:, 3] - existing[:, 1])
        union = area1 + area2 - inter + 1e-9
        return float((inter / union).max())

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        if not self.bank or random.random() > self.p:
            return labels
        img = labels["img"]
        if img.ndim != 3 or img.shape[2] != 9:
            return labels
        if not img.flags.writeable:
            img = img.copy()

        h, w = img.shape[:2]
        instances: Instances = labels["instances"]
        orig_format = instances._bboxes.format
        was_normalized = instances.normalized
        instances.convert_bbox(format="xyxy")
        if was_normalized:
            instances.denormalize(w, h)

        existing_boxes = instances.bboxes.copy() if len(instances) else np.zeros((0, 4), dtype=np.float32)
        existing_cls = labels["cls"].copy() if len(labels["cls"]) else np.zeros((0, 1), dtype=np.float32)

        new_boxes = []
        new_cls = []
        n_paste = random.randint(1, self.max_paste)
        chosen = np.random.choice(len(self.bank), size=n_paste, replace=True, p=self.weights)

        for b_idx in chosen:
            src_idx, cid, box_n = self.bank[int(b_idx)]
            src_img, _, _ = self.dataset.load_image(src_idx)
            if src_img is None or src_img.shape[2] != 9:
                continue
            sh, sw = src_img.shape[:2]
            cx, cy, bw, bh = box_n
            sx1 = max(0, int(round((cx - bw * 0.5) * sw)))
            sy1 = max(0, int(round((cy - bh * 0.5) * sh)))
            sx2 = min(sw, int(round((cx + bw * 0.5) * sw)))
            sy2 = min(sh, int(round((cy + bh * 0.5) * sh)))
            cw, ch = sx2 - sx1, sy2 - sy1
            if cw < 4 or ch < 4:
                continue

            crop = src_img[sy1:sy2, sx1:sx2].copy()
            if random.random() < 0.5:
                crop = np.ascontiguousarray(crop[:, ::-1, :])

            # Slight scale jitter, downscaling oversized crops (e.g. close-up tricycles) to fit cleanly
            scale = random.uniform(0.75, 1.30)
            max_tw, max_th = int(w * 0.45), int(h * 0.45)
            if cw * scale > max_tw or ch * scale > max_th:
                scale = min(max_tw / cw, max_th / ch) * random.uniform(0.65, 0.95)
            tw = max(6, min(w - 4, int(round(cw * scale))))
            th = max(6, min(h - 4, int(round(ch * scale))))

            # Resize each 3-channel modality band cleanly
            bands = [cv2.resize(crop[..., i : i + 3], (tw, th), interpolation=cv2.INTER_LINEAR) for i in range(0, 9, 3)]
            crop_r = np.concatenate(bands, axis=2)

            # Scene-aware vertical placement prior
            if cid == 10:  # uav -> prefer upper 70%
                y_min, y_max = 2, max(3, int(h * 0.70) - th)
            elif cid in (11, 1, 9, 5):  # ground/water objects -> prefer lower 80%
                y_min, y_max = min(int(h * 0.18), max(2, h - th - 2)), max(2, h - th - 2)
            else:
                y_min, y_max = 2, max(2, h - th - 2)
            if y_max < y_min:
                y_min, y_max = 2, max(2, h - th - 2)

            all_boxes = (
                np.concatenate([existing_boxes, np.array(new_boxes, dtype=np.float32)], axis=0)
                if new_boxes
                else existing_boxes
            )
            placed = False
            for _ in range(12):
                px1 = random.randint(2, max(2, w - tw - 2))
                py1 = random.randint(y_min, y_max)
                px2, py2 = px1 + tw, py1 + th
                if self._max_iou((px1, py1, px2, py2), all_boxes) < 0.15:
                    placed = True
                    break
            if not placed:
                continue

            # Soft 2px feathered blending on RGB/IR/D0/D1, crisp mask on D2 (validity)
            feather = min(3, tw // 6, th // 6)
            if feather >= 1:
                mask = np.ones((th, tw), dtype=np.float32)
                for k in range(feather):
                    val = (k + 1) / (feather + 1)
                    mask[k, :] = np.minimum(mask[k, :], val)
                    mask[th - 1 - k, :] = np.minimum(mask[th - 1 - k, :], val)
                    mask[:, k] = np.minimum(mask[:, k], val)
                    mask[:, tw - 1 - k] = np.minimum(mask[:, tw - 1 - k], val)
                m = mask[..., None]
                roi = img[py1:py2, px1:px2]
                blended = roi[..., :8].astype(np.float32) * (1.0 - m) + crop_r[..., :8].astype(np.float32) * m
                img[py1:py2, px1:px2, :8] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
                img[py1:py2, px1:px2, 8] = crop_r[..., 8]
            else:
                img[py1:py2, px1:px2] = crop_r

            new_boxes.append([float(px1), float(py1), float(px2), float(py2)])
            new_cls.append([float(cid)])

        if new_boxes:
            nb = np.array(new_boxes, dtype=np.float32)
            nc = np.array(new_cls, dtype=np.float32)
            all_b = np.concatenate([existing_boxes, nb], axis=0) if len(existing_boxes) else nb
            all_c = np.concatenate([existing_cls, nc], axis=0) if len(existing_cls) else nc
            labels["cls"] = all_c
            labels["instances"] = Instances(
                all_b,
                segments=np.zeros((0, 1000, 2), dtype=np.float32),
                keypoints=None,
                bbox_format="xyxy",
                normalized=False,
            )
            if orig_format != "xyxy":
                labels["instances"].convert_bbox(format=orig_format)
            if was_normalized:
                labels["instances"].normalize(w, h)
        else:
            if orig_format != "xyxy":
                instances.convert_bbox(format=orig_format)
            if was_normalized:
                instances.normalize(w, h)

        labels["img"] = img
        return labels


def compute_rfs_indices(labels: list[dict[str, Any]], threshold: float = 0.06, max_repeat: int = 4) -> list[int]:
    """Compute Repeat Factor Sampling (RFS) index list for long-tail class balancing.

    Standard LVIS formula:
        r_c = max(1, sqrt(t / f_c))
        r_i = min(max_repeat, round(max_{c in img_i} r_c))
    """
    n_imgs = len(labels)
    if n_imgs == 0:
        return []
    if os.environ.get("MMD_DISABLE_RFS", "0") == "1":
        return list(range(n_imgs))

    cls_img_counts: dict[int, int] = {}
    img_classes: list[set[int]] = []
    for lb in labels:
        cls_arr = lb.get("cls")
        cset = {int(c[0]) for c in cls_arr} if cls_arr is not None and len(cls_arr) else set()
        img_classes.append(cset)
        for c in cset:
            cls_img_counts[c] = cls_img_counts.get(c, 0) + 1

    cls_rf = {}
    for c, cnt in cls_img_counts.items():
        freq = cnt / n_imgs
        cls_rf[c] = max(1.0, (threshold / max(freq, 1e-6)) ** 0.5)

    # Keep 0..n_imgs-1 as identity prefix so buffer indices remain valid real indices
    indices: list[int] = list(range(n_imgs))
    for idx, cset in enumerate(img_classes):
        if not cset:
            continue
        rep = min(max_repeat, max(1, int(round(max(cls_rf[c] for c in cset)))))
        if rep > 1:
            indices.extend([idx] * (rep - 1))
    return indices
