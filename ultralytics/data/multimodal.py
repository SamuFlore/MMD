"""Read spatially aligned visible, infrared, and depth images consistently.

Supports:
- channels=7 (legacy baseline): RGB(3) + IR(3) + Depth(1)
- channels=9 (upgraded): RGB(3) + IR(3) + Depth3(3: [inv_lin, inv_log, valid_mask])
  where uint16 ZED metric depth (0=invalid, 1..20000mm) is properly scaled and
  inverted to match uint8 JPG disparity polarity (near=bright, far=dark, invalid=0),
  preserving full dynamic range and explicit stereo-hole / all-zero validity.
"""

from pathlib import Path

import cv2
import numpy as np

MAX_DEPTH_MM = 20000.0
_LOG_DENOM = float(np.log1p(MAX_DEPTH_MM / 1000.0))


def encode_depth_3ch(image: np.ndarray) -> np.ndarray:
    """Encode raw depth (uint16 metric mm or uint8 disparity) into 3 aligned uint8 channels.

    Returns (H, W, 3) uint8:
        ch0: inverted linear depth / disparity (near=255, far=1, invalid=0)
        ch1: inverted log depth / perceptual disparity (high mid-range contrast, invalid=0)
        ch2: validity mask (valid=255, hole/missing=0)
    """
    if image.ndim == 3:
        if image.shape[2] == 1:
            gray = image[:, :, 0]
        elif image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported depth image shape {image.shape}")
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f"Unsupported depth image shape {image.shape}")

    if gray.dtype == np.uint16:
        d = gray.astype(np.float32)
        valid = d > 0.0
        d_clip = np.clip(d, 0.0, MAX_DEPTH_MM)
        # Near -> 255, Far (20m) -> 1, Invalid (0) -> 0
        inv_lin = np.where(valid, (1.0 - d_clip / MAX_DEPTH_MM) * 254.0 + 1.0, 0.0)
        inv_log = np.where(valid, (1.0 - np.log1p(d_clip / 1000.0) / _LOG_DENOM) * 254.0 + 1.0, 0.0)
        v_mask = np.where(valid, 255.0, 0.0)
        out = np.stack((inv_lin, inv_log, v_mask), axis=-1)
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    # uint8 disparity-style depth (e.g. 360x640 JPG frames: near=bright, sky/missing=0)
    d = gray.astype(np.float32)
    valid = d > 0.0
    ch0 = d
    ch1 = np.where(valid, np.sqrt(np.clip(d / 255.0, 0.0, 1.0)) * 255.0, 0.0)
    ch2 = np.where(valid, 255.0, 0.0)
    out = np.stack((ch0, ch1, ch2), axis=-1)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _encode_depth_1ch_legacy(image: np.ndarray, path: Path) -> np.ndarray:
    """Legacy 1-channel uint8 depth conversion kept for 7-channel checkpoint compatibility."""
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim != 2:
        raise ValueError(f"Unsupported depth image shape {image.shape}: {path}")
    if image.dtype != np.uint8:
        if image.dtype == np.uint16:
            np.right_shift(image, 8, out=image)
            image = image.astype(np.uint8)
        elif np.issubdtype(image.dtype, np.integer):
            max_value = np.iinfo(image.dtype).max
            image //= max(1, max_value // 255)
            image = np.clip(image, 0, 255).astype(np.uint8)
        else:
            np.clip(image, 0.0, 255.0, out=image)
            image = image.astype(np.uint8)
    return image[..., None]


def read_three_modal_image(filename, channels: int = 7) -> np.ndarray:
    """Load aligned RGB, infrared, and depth data as a 7- or 9-channel uint8 image."""
    if channels not in (7, 9):
        raise ValueError(f"read_three_modal_image supports channels=7 or 9, got {channels}")
    visible = Path(filename)
    parts = list(visible.parts)
    if "visible" not in parts[:-1]:
        raise ValueError(f"Expected an image inside a 'visible' directory: {visible}")
    index = max(i for i, part in enumerate(parts[:-1]) if part == "visible")
    images = []
    for modality in ("visible", "infrared", "depth"):
        paired = parts.copy()
        paired[index] = modality
        path = Path(*paired)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {modality} image: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED if modality == "depth" else cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode {modality} image: {path}")
        if modality == "depth":
            image = encode_depth_3ch(image) if channels == 9 else _encode_depth_1ch_legacy(image, path)
        images.append(image)
    return np.concatenate(images, axis=-1)
