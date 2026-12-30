"""Multimodal RGB+IR+Depth3 training entry point with verified COCO weight transfer.

Features:
- Supports 9-channel RGB + IR + Depth3 (`inv_lin, inv_log, valid_mask`) mid-level gated fusion models
  (`rgbdt-midfusion-yolo11*.yaml`, `rgbdt-midfusion-yolo11*-p2.yaml`, `rgbdt-midfusion-yolo26*-p2.yaml`).
- Explicitly transfers COCO-pretrained weights into:
    1) Stream 1 RGB Backbone (100% exact match),
    2) Stream 2 Auxiliary IR+Depth3 Stem (both `conv_ir` & `conv_depth` from COCO `model.0`)
       and Auxiliary Encoder layers (matching sub-tensors),
    3) Matching PANet Neck blocks and Detect box-regression heads (`cv2` / `one2one_cv2`).
- Uses a custom DetectionTrainer subclass so transferred weights are guaranteed never to be
  silently reset by `YOLO.train()`.
- Prints full 12-class validation AP@50 and AP@50-95 after training.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER

ROOT = Path(__file__).resolve().parent.parent


def _copy_layer_prefix(
    src_sd: dict[str, torch.Tensor],
    dst_sd: dict[str, torch.Tensor],
    src_prefix: str,
    dst_prefix: str,
    copied: set[str],
) -> int:
    """Copy all tensors matching relative key and exact shape from src_prefix to dst_prefix."""
    n = 0
    for sk, sv in src_sd.items():
        if not sk.startswith(src_prefix):
            continue
        rel = sk[len(src_prefix) :]
        dk = dst_prefix + rel
        if dk in dst_sd and dk not in copied and dst_sd[dk].shape == sv.shape:
            dst_sd[dk] = sv.clone().to(dtype=dst_sd[dk].dtype)
            copied.add(dk)
            n += 1
    return n


def transfer_coco_to_multimodal(model: torch.nn.Module, pretrained_path: str) -> dict[str, int]:
    """Transfer COCO-pretrained YOLO11/YOLO26 weights into our dual-stream mid-fusion model."""
    src_model, _ = load_checkpoint(pretrained_path)
    src_sd = src_model.float().state_dict()
    dst_sd = model.state_dict()
    copied: set[str] = set()

    n_layers = len(model.model)
    is_p2 = n_layers >= 44  # P2-P5 midfusion has 46 layers (0..45)
    is_lite_v2 = n_layers == 37  # LiteFusion-v2 BiCMGFuse P3-P5 has 37 layers (0..36)
    is_lite = n_layers == 34  # LiteFusion-v1 P3-P5 has 34 layers (0..33)
    stats = {"rgb_backbone": 0, "aux_stem": 0, "aux_backbone": 0, "neck": 0, "detect": 0}

    # Check if this is our dual-stream midfusion layout (layer 0 = ModalInput, layer 1 = ModalSlice)
    first_cls = model.model[0].__class__.__name__
    if first_cls != "ModalInput":
        # Fallback for single-stream / ThreeModalFusion models: transfer matching layer indices + first conv into RGB/IR
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k] = v.clone().to(dtype=dst_sd[k].dtype)
                copied.add(k)
                stats["rgb_backbone"] += 1
        stats["aux_stem"] += _copy_layer_prefix(src_sd, dst_sd, "model.0.", "model.0.conv_rgb.", copied)
        stats["aux_stem"] += _copy_layer_prefix(src_sd, dst_sd, "model.0.", "model.0.conv_ir.", copied)
        model.load_state_dict(dst_sd, strict=False)
        LOGGER.info(f"[COCO Transfer fallback] Loaded {len(copied)}/{len(dst_sd)} tensors from {pretrained_path}")
        return stats

    # 1. Stream 1: RGB Backbone (src model.0..10 -> dst model.2..12)
    for src_i in range(11):
        dst_i = src_i + 2
        stats["rgb_backbone"] += _copy_layer_prefix(src_sd, dst_sd, f"model.{src_i}.", f"model.{dst_i}.", copied)

    # 2. Stream 2: Auxiliary IR + Depth3 Stem (src model.0 -> dst model.13.conv_ir & conv_depth)
    stats["aux_stem"] += _copy_layer_prefix(src_sd, dst_sd, "model.0.", "model.13.conv_ir.", copied)
    stats["aux_stem"] += _copy_layer_prefix(src_sd, dst_sd, "model.0.", "model.13.conv_depth.", copied)

    # 3. Stream 2: Auxiliary Backbone
    if is_lite_v2:
        # LiteFusion-v2: layers 14, 15, 16 match COCO model.1, 2, 3!
        for src_i in (1, 2, 3):
            stats["aux_backbone"] += _copy_layer_prefix(src_sd, dst_sd, f"model.{src_i}.", f"model.{src_i + 13}.", copied)
    elif is_lite:
        # LiteFusion-v1: layer 14 matches COCO model.1 (Conv 64->128 s=2)
        stats["aux_backbone"] += _copy_layer_prefix(src_sd, dst_sd, "model.1.", "model.14.", copied)
    else:
        for src_i in range(1, 10):
            dst_i = src_i + 13
            stats["aux_backbone"] += _copy_layer_prefix(src_sd, dst_sd, f"model.{src_i}.", f"model.{dst_i}.", copied)

    # 4. PANet Neck mapping
    if is_p2:
        # P2-P5 midfusion: src (13, 16, 17, 19, 20, 22) -> dst (29, 32, 39, 41, 42, 44)
        neck_map = [(13, 29), (16, 32), (17, 39), (19, 41), (20, 42), (22, 44)]
        det_src, det_dst = 23, 45
        head_idx_map = [(0, 1), (1, 2), (2, 3)]
    elif is_lite_v2:
        # LiteFusion-v2 P3-P5: src (13, 16, 17, 19, 20, 22) -> dst (26, 29, 30, 32, 33, 35)
        neck_map = [(13, 26), (16, 29), (17, 30), (19, 32), (20, 33), (22, 35)]
        det_src, det_dst = 23, 36
        head_idx_map = [(0, 0), (1, 1), (2, 2)]
    elif is_lite:
        # LiteFusion-v1 P3-P5: src (13, 16, 17, 19, 20, 22) -> dst (23, 26, 27, 29, 30, 32)
        neck_map = [(13, 23), (16, 26), (17, 27), (19, 29), (20, 30), (22, 32)]
        det_src, det_dst = 23, 33
        head_idx_map = [(0, 0), (1, 1), (2, 2)]
    else:
        # P3-P5 midfusion: src (13, 16, 17, 19, 20, 22) -> dst (28, 31, 32, 34, 35, 37)
        neck_map = [(13, 28), (16, 31), (17, 32), (19, 34), (20, 35), (22, 37)]
        det_src, det_dst = 23, 38
        head_idx_map = [(0, 0), (1, 1), (2, 2)]

    for src_i, dst_i in neck_map:
        stats["neck"] += _copy_layer_prefix(src_sd, dst_sd, f"model.{src_i}.", f"model.{dst_i}.", copied)

    # 5. Detect head box regression branches (`cv2` and `one2one_cv2`; skip nc-dependent final cls conv if shape differs)
    for branch in ("cv2", "one2one_cv2"):
        for s_h, d_h in head_idx_map:
            stats["detect"] += _copy_layer_prefix(
                src_sd,
                dst_sd,
                f"model.{det_src}.{branch}.{s_h}.",
                f"model.{det_dst}.{branch}.{d_h}.",
                copied,
            )

    model.load_state_dict(dst_sd, strict=False)
    total = len(copied)
    LOGGER.info(
        f"[COCO Transfer] Loaded {total}/{len(dst_sd)} tensors from {Path(pretrained_path).name} | "
        f"RGB_bb={stats['rgb_backbone']}, Aux_stem={stats['aux_stem']}, Aux_bb={stats['aux_backbone']}, "
        f"Neck={stats['neck']}, Detect_reg={stats['detect']}"
    )
    if total == 0:
        raise RuntimeError(f"Zero tensors transferred from {pretrained_path}; check architecture/scale match!")
    return stats


def _identify_aux_layer_indices(model: torch.nn.Module) -> set[int]:
    """Identify layer indices belonging to the Aux IR+Depth branch and CMGFuse modules."""
    layers = getattr(model, "model", None)
    if layers is None:
        return set()
    aux_start = None
    aux_end = None
    aux_indices: set[int] = set()
    FUSE_NAMES = ("CMGFuse", "BiCMGFuse")
    for idx, mod in enumerate(layers):
        cname = mod.__class__.__name__
        if cname == "AuxModalStem":
            aux_start = idx
        elif cname in FUSE_NAMES:
            aux_indices.add(idx)
            if aux_end is None:
                aux_end = idx
    # Every layer from AuxModalStem up to the layer just before the first CMGFuse (or RGB head proj) is Aux branch
    if aux_start is not None:
        # Walk forward from AuxModalStem: layers whose `f` only references previous aux layers belong to Aux branch
        aux_indices.add(aux_start)
        for idx in range(aux_start + 1, len(layers)):
            mod = layers[idx]
            f = getattr(mod, "f", -1)
            cname = mod.__class__.__name__
            if cname in FUSE_NAMES:
                aux_indices.add(idx)
                continue
            src_idx = (idx - 1) if f == -1 else (f if isinstance(f, int) else None)
            if src_idx is not None and src_idx in aux_indices and cname not in ("AIFI", "Upsample", "Concat", "Detect", "RTDETRDecoder"):
                # Stop if this is a head layer coming after a CMGFuse/BiCMGFuse
                if layers[src_idx].__class__.__name__ not in FUSE_NAMES:
                    aux_indices.add(idx)
    return aux_indices


def build_multimodal_optimizer(
    model: torch.nn.Module,
    name: str = "AdamW",
    lr: float = 0.0005,
    momentum: float = 0.9,
    decay: float = 0.001,
    aux_lr_mult: float = 3.0,
) -> torch.optim.Optimizer:
    """Build optimizer with higher LR for Aux/CMGFuse layers and zero weight decay on CMGFuse.gamma."""
    import torch.nn as nn
    import torch.optim as optim

    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    aux_ids = _identify_aux_layer_indices(model)
    aux_prefixes = tuple(f"model.{i}." for i in aux_ids)

    g_base_w, g_base_nd, g_base_b = [], [], []
    g_aux_w, g_aux_nd = [], []
    gamma_count = 0

    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            fullname = f"{module_name}.{param_name}" if module_name else param_name
            is_aux = fullname.startswith(aux_prefixes)
            is_gamma = param_name == "gamma" or fullname.endswith(".gamma")
            if is_gamma:
                gamma_count += 1
            if is_aux:
                if is_gamma or "bias" in param_name or isinstance(module, bn) or "logit_scale" in fullname:
                    g_aux_nd.append(param)
                else:
                    g_aux_w.append(param)
            else:
                if "bias" in param_name:
                    g_base_b.append(param)
                elif isinstance(module, bn) or "logit_scale" in fullname or is_gamma:
                    g_base_nd.append(param)
                else:
                    g_base_w.append(param)

    opt_name = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD", "nadam": "NAdam", "radam": "RAdam"}.get(
        name.lower(), "AdamW"
    )
    if opt_name == "SGD":
        base_kw = dict(lr=lr, momentum=momentum, nesterov=True)
    else:
        base_kw = dict(lr=lr, betas=(momentum, 0.999))

    aux_lr = lr * float(aux_lr_mult)
    groups = [
        {"params": g_base_w, **base_kw, "weight_decay": decay, "param_group": "weight"},
        {"params": g_base_nd, **base_kw, "weight_decay": 0.0, "param_group": "bn"},
        {"params": g_base_b, **base_kw, "weight_decay": 0.0, "param_group": "bias"},
    ]
    if g_aux_w:
        groups.append({"params": g_aux_w, **{**base_kw, "lr": aux_lr}, "weight_decay": decay, "param_group": "aux_weight"})
    if g_aux_nd:
        groups.append({"params": g_aux_nd, **{**base_kw, "lr": aux_lr}, "weight_decay": 0.0, "param_group": "aux_no_decay"})

    optimizer = getattr(optim, opt_name)(params=groups)
    LOGGER.info(
        f"[Multimodal Optimizer] {opt_name}(base_lr={lr}, aux_lr={aux_lr} [{aux_lr_mult}x], decay={decay}) | "
        f"aux_layers={sorted(aux_ids)}, zero_wd_gammas={gamma_count} | "
        f"groups: base_w={len(g_base_w)}, base_nd={len(g_base_nd)}, base_b={len(g_base_b)}, "
        f"aux_w={len(g_aux_w)}, aux_nd={len(g_aux_nd)}"
    )
    return optimizer


def enable_grad_checkpointing(model: torch.nn.Module) -> int:
    """Wrap heavy backbone/neck/fusion blocks with non-reentrant activation checkpointing.

    Safe to call on `trainer.model` inside `on_train_start` (after `ModelEMA` deepcopy),
    so saved `best.pt`/`last.pt` (derived from `ema.ema`) remain 100% standard picklable modules.
    """
    import torch.utils.checkpoint as cp

    target_names = {"C3k2", "C2PSA", "SPPF", "BiCMGFuse", "CMGFuse", "HGBlock", "RepC3", "AIFI"}
    wrapped = 0
    layers = getattr(model, "model", None)
    if layers is None:
        return 0
    for mod in layers:
        if mod.__class__.__name__ in target_names and not getattr(mod, "_mmd_ckpt_wrapped", False):
            orig_fwd = mod.forward

            def _make_ckpt_fwd(fn):
                def _ckpt_fwd(x):
                    if not torch.is_grad_enabled():
                        return fn(x)
                    if isinstance(x, list):
                        return cp.checkpoint(lambda *ts: fn(list(ts)), *x, use_reentrant=False)
                    return cp.checkpoint(fn, x, use_reentrant=False)

                return _ckpt_fwd

            mod.forward = _make_ckpt_fwd(orig_fwd)
            mod._mmd_ckpt_wrapped = True
            wrapped += 1
    LOGGER.info(f"[GradCkpt] Wrapped {wrapped} heavy blocks with non-reentrant activation checkpointing.")
    return wrapped


def make_trainer_class(pretrained_coco: str | None, aux_lr_mult: float = 3.0, grad_ckpt: bool = False):
    """Create a DetectionTrainer subclass that injects COCO transfer, differential Aux LR, and optional GradCkpt."""

    class MultimodalDetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose: bool = True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            # Only transfer COCO init when starting fresh (weights is None, not resuming from a trained multimodal ckpt)
            if weights is None and pretrained_coco:
                transfer_coco_to_multimodal(model, pretrained_coco)
            return model

        def _setup_train(self):
            super()._setup_train()
            if grad_ckpt:
                enable_grad_checkpointing(self.model)

        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
            if aux_lr_mult != 1.0 or any(m.__class__.__name__ in ("CMGFuse", "BiCMGFuse") for m in model.modules()):
                return build_multimodal_optimizer(
                    model,
                    name=("AdamW" if name == "auto" else name),
                    lr=lr,
                    momentum=momentum,
                    decay=decay,
                    aux_lr_mult=aux_lr_mult,
                )
            return super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)

    return MultimodalDetectionTrainer


def main():
    parser = argparse.ArgumentParser(description="Train multimodal RGB+IR+Depth3 YOLO detector.")
    parser.add_argument("--model", type=str, required=True, help="Model YAML path (with scale letter, e.g. ...yolo11l-p2.yaml)")
    parser.add_argument("--data", type=str, required=True, help="Dataset YAML path (e.g. splits_5fold/fold0_ch9.yaml)")
    parser.add_argument("--pretrained", type=str, default="", help="Path to COCO pretrained .pt weights for multimodal transfer")
    parser.add_argument("--finetune", type=str, default="", help="Path to trained multimodal .pt checkpoint for fresh-schedule Round-2 finetuning")
    parser.add_argument("--resume", type=str, default="", help="Path to multimodal checkpoint .pt to resume exact epoch/optimizer state")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--cache", type=str, default="ram", help="ram | disk | false")
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.0008)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=float, default=5.0)
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic probability (e.g. 0.75 to avoid slicing huge tricycles)")
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--aux-lr-mult", type=float, default=3.0, help="LR multiplier for Aux branch & CMGFuse layers")
    parser.add_argument("--cos-lr", action="store_true", default=True)
    parser.add_argument("--no-cos-lr", dest="cos_lr", action="store_false")
    parser.add_argument("--multi-scale", type=float, default=0.0)
    parser.add_argument("--mixup", type=float, default=0.10)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--degrees", type=float, default=5.0)
    parser.add_argument("--box", type=float, default=7.5)
    parser.add_argument("--cls", type=float, default=0.6)
    parser.add_argument("--dfl", type=float, default=1.5)
    parser.add_argument("--nwd-weight", type=float, default=0.0, help="Optional NWD tiny-object box loss blend (e.g. 0.2)")
    parser.add_argument("--nwd-c", type=float, default=12.8, help="NWD scale constant in pixels")
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default=str(ROOT / "runs/mmd"))
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--grad-ckpt", action="store_true", default=False, help="Enable selective activation checkpointing for 8GB GPUs")
    parser.add_argument("--plots", action="store_true", default=False)
    args = parser.parse_args()

    cache_val = False if args.cache.lower() in ("false", "none", "0", "") else args.cache
    os.environ["MMD_NWD_WEIGHT"] = str(args.nwd_weight)
    os.environ["MMD_NWD_C"] = str(args.nwd_c)

    if args.resume:
        model = YOLO(args.resume)
        trainer_cls = DetectionTrainer
        pretrained_arg = False
        resume_arg = True
    elif args.finetune:
        if not Path(args.finetune).is_file():
            raise FileNotFoundError(f"Finetune checkpoint not found: {args.finetune}")
        model = YOLO(args.finetune)
        trainer_cls = make_trainer_class(None, aux_lr_mult=args.aux_lr_mult, grad_ckpt=args.grad_ckpt)
        pretrained_arg = args.finetune
        resume_arg = False
    else:
        model = YOLO(args.model)
        pretrained_path = args.pretrained if args.pretrained and Path(args.pretrained).is_file() else None
        if args.pretrained and pretrained_path is None:
            raise FileNotFoundError(f"Pretrained weights not found: {args.pretrained}")
        trainer_cls = make_trainer_class(pretrained_path, aux_lr_mult=args.aux_lr_mult, grad_ckpt=args.grad_ckpt)
        pretrained_arg = False
        resume_arg = False

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=cache_val,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        cos_lr=args.cos_lr,
        multi_scale=args.multi_scale,
        mixup=args.mixup,
        scale=args.scale,
        degrees=args.degrees,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        box=args.box,
        cls=args.cls,
        dfl=args.dfl,
        patience=args.patience,
        seed=args.seed,
        fraction=args.fraction,
        pretrained=pretrained_arg,
        resume=resume_arg,
        plots=args.plots,
        amp=args.amp,
        trainer=trainer_cls,
    )
    results = model.train(**train_kwargs)

    # Print per-class AP50 & AP50-95 summary from best checkpoint
    best_pt = Path(args.project) / args.name / "weights" / "best.pt"
    if best_pt.is_file():
        LOGGER.info(f"\n=== Final Best Checkpoint Validation: {best_pt} ===")
        best_model = YOLO(str(best_pt))
        m = best_model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=max(1, args.batch),
            device=args.device,
            workers=args.workers,
            plots=False,
            verbose=False,
        )
        print(f"{'ID':>2} {'Class':<13} {'P':>7} {'R':>7} {'AP50':>7} {'AP50-95':>8}")
        for i in range(len(best_model.names)):
            print(f"{i:>2} {best_model.names[i]:<13} {m.box.p[i]:>7.4f} {m.box.r[i]:>7.4f} {m.box.ap50[i]:>7.4f} {m.box.ap[i]:>8.4f}")
        print(f"ALL           P={m.box.mp:.4f} R={m.box.mr:.4f} mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f}")
    return results


if __name__ == "__main__":
    main()
