"""Comprehensive 7-mode Modality Robustness & Fusion Diagnostics Benchmark (Fold Val).

Evaluates any 9-channel multimodal YOLO/RT-DETR checkpoint across sensor availability / degradation modes:
  1. full         : Clean RGB + IR + Depth3
  2. rgb_only     : RGB only (IR=0, Depth=0)
  3. rgb_ir       : RGB + IR (Depth=0)
  4. rgb_depth    : RGB + Depth3 (IR=0)
  5. dark_rgb_all : Severe Night/Low-Light RGB (0.15x brightness + sensor noise) + clean IR + Depth3
  6. ir_depth     : NO RGB! (RGB=0, IR + Depth3 only) -- directly tests RGB-absent robustness
  7. ir_only      : IR only (RGB=0, Depth=0)

Reuses `_predict_single_view` and `eval_competition.evaluate` for 100% parity with official inference/scoring.
Also records internal BiCMGFuse/CMGFuse statistics (`gamma`, and BiCMGFuse average routing weights `w_rgb`/`w_aux`).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ultralytics import RTDETR, YOLO
from ultralytics.data.multimodal import read_three_modal_image
from ultralytics.nn.modules.multimodal import BiCMGFuse, CMGFuse

from eval_competition import CLASS_NAMES, evaluate
from predict_mmd import _predict_single_view


def _apply_mode(img9: np.ndarray, mode: str, seed: int = 0) -> np.ndarray:
    out = img9.copy()
    if mode == "full":
        return out
    if mode == "rgb_only":
        out[..., 3:9] = 0
    elif mode == "rgb_ir":
        out[..., 6:9] = 0
    elif mode == "rgb_depth":
        out[..., 3:6] = 0
    elif mode == "ir_depth":
        out[..., 0:3] = 0
    elif mode == "ir_only":
        out[..., 0:3] = 0
        out[..., 6:9] = 0
    elif mode == "depth_only":
        out[..., 0:6] = 0
    elif mode == "dark_rgb_all":
        rng = np.random.default_rng(seed)
        rgb = out[..., 0:3].astype(np.float32) * 0.15 + rng.normal(0.0, 6.0, out[..., 0:3].shape).astype(np.float32)
        out[..., 0:3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return out


def _attach_bicmg_stats_hooks(nn_model: torch.nn.Module):
    stats: dict[str, dict[str, list[float]]] = {}
    handles = []

    def make_hook(name: str, mod: BiCMGFuse):
        stats[name] = {"w_rgb": [], "w_aux": []}

        def hook(_m, inputs, _output):
            with torch.no_grad():
                f_rgb, f_aux, raw_x = inputs[0]
                h, w = f_rgb.shape[2], f_rgb.shape[3]
                dtype = f_rgb.dtype
                fa = mod.in_proj(f_aux)
                if fa.shape[2:] != (h, w):
                    fa = F.interpolate(fa, size=(h, w), mode="bilinear", align_corners=False)
                fa_al = mod.align_pw(mod.dw_k5(fa) + mod.dw_d2(fa))
                rgb_raw = raw_x[:, 0:3]
                rgb_valid = F.adaptive_avg_pool2d((rgb_raw.amax(dim=1, keepdim=True) > 0.02).to(dtype), (h, w))
                rgb_lum = F.adaptive_avg_pool2d(rgb_raw.mean(dim=1, keepdim=True).to(dtype), (h, w))
                ir_valid = F.adaptive_avg_pool2d((raw_x[:, 3:6].amax(dim=1, keepdim=True) > 0.01).to(dtype), (h, w))
                d_valid = F.adaptive_avg_pool2d((raw_x[:, 8:9] > 0.5).to(dtype), (h, w))
                aux_valid = torch.maximum(ir_valid, d_valid)
                d_rgb = f_rgb.mean(dim=(2, 3), keepdim=True) + f_rgb.amax(dim=(2, 3), keepdim=True)
                d_aux = fa_al.mean(dim=(2, 3), keepdim=True) + fa_al.amax(dim=(2, 3), keepdim=True)
                g_rgb, g_aux = mod.ch_mlp(torch.cat((d_rgb, d_aux), dim=1)).chunk(2, dim=1)
                s_feat = mod.spatial_trunk(
                    torch.cat(
                        (mod.spatial_rgb(f_rgb * g_rgb), mod.spatial_aux(fa_al * g_aux), rgb_valid, rgb_lum, ir_valid, d_valid),
                        dim=1,
                    )
                )
                mix_logits = mod.mix_head(s_feat).float()
                val_bias = torch.cat((rgb_valid, aux_valid), dim=1).float().clamp(min=1e-4).log()
                w_mix = torch.softmax(mix_logits + val_bias, dim=1)
                stats[name]["w_rgb"].append(float(w_mix[:, 0].mean().item()))
                stats[name]["w_aux"].append(float(w_mix[:, 1].mean().item()))

        return hook

    for idx, mod in enumerate(nn_model.model):
        if isinstance(mod, BiCMGFuse):
            handles.append(mod.register_forward_hook(make_hook(f"L{idx}", mod)))
    return stats, handles


def _write_yolo_txt(path: Path, xyxyn: np.ndarray, scores: np.ndarray, cls: np.ndarray, max_det: int = 100):
    lines = []
    if len(scores):
        order = np.argsort(-scores)[:max_det]
        for idx in order:
            x1, y1, x2, y2 = xyxyn[idx]
            bw = float(x2 - x1)
            bh = float(y2 - y1)
            if bw < 1e-4 or bh < 1e-4:
                continue
            cx = float(np.clip((x1 + x2) * 0.5, 0.0, 1.0))
            cy = float(np.clip((y1 + y2) * 0.5, 0.0, 1.0))
            bw = float(np.clip(bw, 1e-4, 1.0))
            bh = float(np.clip(bh, 1e-4, 1.0))
            sc = float(np.clip(scores[idx], 0.0, 1.0))
            lines.append(f"{int(cls[idx])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {sc:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


@torch.no_grad()
def evaluate_checkpoint(
    weights: str,
    val_list: str,
    gt_dir: str,
    imgsz: int,
    modes: list[str],
    device: str = "0",
    conf: float = 0.001,
    iou: float = 0.70,
    max_det: int = 100,
    is_rtdetr: bool = False,
) -> dict:
    dev = torch.device(f"cuda:{device}" if device != "cpu" and torch.cuda.is_available() else "cpu")
    wrapper = RTDETR(weights) if is_rtdetr else YOLO(weights)
    nn_m = wrapper.model.to(dev).eval()
    use_half = (not is_rtdetr) and dev.type == "cuda"
    if use_half:
        nn_m.half()

    gamma_info = {}
    for idx, mod in enumerate(nn_m.model):
        if isinstance(mod, (CMGFuse, BiCMGFuse)):
            g = mod.gamma.detach().float().abs()
            gamma_info[f"L{idx}_{mod.__class__.__name__}"] = {
                "mean_abs": round(float(g.mean().item()), 4),
                "max_abs": round(float(g.max().item()), 4),
            }

    img_paths = [Path(line.strip()) for line in Path(val_list).read_text().splitlines() if line.strip()]
    stems = [p.stem for p in img_paths]
    print(f"\n=== Modality Ablation: {Path(weights).parent.parent.name} ({'RT-DETR' if is_rtdetr else 'YOLO'}, imgsz={imgsz}, n={len(img_paths)}) ===")
    print(f"Fusion gammas: {gamma_info}")

    # Load 9ch images lazily per image? Reading 439 images once and looping all modes per image avoids 7x PNG decode AND zero RAM bloat!
    mode_dirs = {m: Path(tempfile.mkdtemp(prefix=f"mmd_abl_{m}_")) for m in modes}
    mode_route_accum: dict[str, dict[str, dict[str, list[float]]]] = {m: {} for m in modes}

    try:
        for idx_i, p in enumerate(img_paths):
            im9 = read_three_modal_image(str(p), channels=9)
            for mode in modes:
                bicmg_stats, handles = _attach_bicmg_stats_hooks(nn_m)
                im_m = _apply_mode(im9, mode, seed=1000 + idx_i)
                xyxyn, scores, cls = _predict_single_view(
                    wrapper,
                    im_m,
                    imgsz=imgsz,
                    conf=conf,
                    iou=iou,
                    max_det=max_det,
                    hflip=False,
                    device=device,
                    pad_stride=0.5,
                    multi_label=True,
                    half=use_half,
                )
                for h in handles:
                    h.remove()
                for k, v in bicmg_stats.items():
                    dst = mode_route_accum[mode].setdefault(k, {"w_rgb": [], "w_aux": []})
                    dst["w_rgb"].extend(v["w_rgb"])
                    dst["w_aux"].extend(v["w_aux"])
                _write_yolo_txt(mode_dirs[mode] / f"{p.stem}.txt", xyxyn, scores, cls, max_det=max_det)
            if (idx_i + 1) % 100 == 0 or (idx_i + 1) == len(img_paths):
                print(f"  processed {idx_i + 1}/{len(img_paths)} images across {len(modes)} modes...")

        results = {"weights": weights, "imgsz": imgsz, "gammas": gamma_info, "modes": {}}
        for mode in modes:
            rep = evaluate(stems, Path(gt_dir), mode_dirs[mode], max_det=max_det)
            route_summary = {
                k: {"w_rgb": round(float(np.mean(v["w_rgb"])), 4), "w_aux": round(float(np.mean(v["w_aux"])), 4)}
                for k, v in mode_route_accum[mode].items()
                if v["w_rgb"]
            }
            ap101 = rep["ap101_mat"].mean(axis=1)
            results["modes"][mode] = {
                "mAP50": round(float(rep["map50_101"]), 4),
                "mAP75": round(float(rep["map75_101"]), 4),
                "mAP50_95": round(float(rep["map50_95_101"]), 4),
                "mAP50_95_exact": round(float(rep["map50_95_all"]), 4),
                "per_class_ap50_95": {CLASS_NAMES[c]: round(float(ap101[c]), 4) for c in range(len(ap101))},
                "routing": route_summary,
            }
            r_str = " | ".join(f"{k}:rgb={v['w_rgb']:.3f}/aux={v['w_aux']:.3f}" for k, v in route_summary.items())
            print(
                f"  [{mode:12s}] mAP50={rep['map50_101']:.4f} | mAP75={rep['map75_101']:.4f} | "
                f"mAP50-95={rep['map50_95_101']:.4f}" + (f"  || {r_str}" if r_str else "")
            )
    finally:
        import shutil
        for d in mode_dirs.values():
            shutil.rmtree(d, ignore_errors=True)

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--val-list", default=str(ROOT / "ultralytics/cfg/datasets/splits_5fold/fold0_val.txt"))
    p.add_argument("--gt-dir", default=str(ROOT / "data/Train2000/labels"))
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument(
        "--modes",
        nargs="+",
        default=["full", "rgb_only", "rgb_ir", "rgb_depth", "dark_rgb_all", "ir_depth", "ir_only"],
    )
    p.add_argument("--device", default="0")
    p.add_argument("--rtdetr", action="store_true")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    res = evaluate_checkpoint(
        weights=args.weights,
        val_list=args.val_list,
        gt_dir=args.gt_dir,
        imgsz=args.imgsz,
        modes=args.modes,
        device=args.device,
        is_rtdetr=args.rtdetr,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
