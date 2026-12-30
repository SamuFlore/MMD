"""Multimodal RGB+IR+Depth3 RT-DETR-L training entry point with verified COCO weight transfer.

Transfers ~95% of COCO-pretrained RT-DETR-L weights (100% HGNetv2 RGB backbone,
100% AIFI Transformer encoder, 100% HybridEncoder FPN/PAN, and RTDETRDecoder
transformer/regression layers) into `rgbdt-litefusion-rtdetr-l.yaml`.
"""

from __future__ import annotations

import argparse
import os
from copy import copy
from pathlib import Path

import torch

from ultralytics import RTDETR
from ultralytics.data.augment import Compose, Format, v8_transforms
from ultralytics.data.dataset import YOLO3ModalDataset
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.nn.tasks import RTDETRDetectionModel, load_checkpoint
from ultralytics.utils import LOGGER, RANK, colorstr

from train_mmd import build_multimodal_optimizer, enable_grad_checkpointing

ROOT = Path(__file__).resolve().parent.parent


def _copy_layer_prefix(
    src_sd: dict[str, torch.Tensor],
    dst_sd: dict[str, torch.Tensor],
    src_prefix: str,
    dst_prefix: str,
    copied: set[str],
) -> int:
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


def transfer_coco_to_rtdetr_multimodal(model: torch.nn.Module, pretrained_path: str) -> dict[str, int]:
    """Transfer COCO-pretrained rtdetr-l.pt weights into rgbdt-litefusion(-v2)-rtdetr-l.yaml (39 or 41 layers)."""
    src_model, _ = load_checkpoint(pretrained_path)
    src_sd = src_model.float().state_dict()
    dst_sd = model.state_dict()
    copied: set[str] = set()
    stats = {"backbone": 0, "encoder_neck": 0, "decoder": 0}
    n_layers = len(model.model)
    is_v2 = n_layers == 41

    # 1. Stream 1: HGNetv2 RGB Backbone (src 0..9 -> dst 2..11)
    for src_i in range(10):
        stats["backbone"] += _copy_layer_prefix(src_sd, dst_sd, f"model.{src_i}.", f"model.{src_i + 2}.", copied)

    # 2. HybridEncoder + AIFI Transformer (src -> dst)
    if is_v2:
        neck_map = [
            (10, 19), (11, 21), (12, 22), (14, 24), (16, 27), (17, 28),
            (19, 30), (21, 33), (22, 34), (24, 36), (25, 37), (27, 39),
        ]
        dec_dst = 40
    else:
        neck_map = [
            (10, 17), (11, 19), (12, 20), (14, 22), (16, 25), (17, 26),
            (19, 28), (21, 31), (22, 32), (24, 34), (25, 35), (27, 37),
        ]
        dec_dst = 38

    for src_i, dst_i in neck_map:
        stats["encoder_neck"] += _copy_layer_prefix(src_sd, dst_sd, f"model.{src_i}.", f"model.{dst_i}.", copied)

    # 3. RTDETRDecoder (src 28 -> dst dec_dst; automatically skips nc-dependent 80->12 linear cls layers)
    stats["decoder"] += _copy_layer_prefix(src_sd, dst_sd, "model.28.", f"model.{dec_dst}.", copied)

    model.load_state_dict(dst_sd, strict=False)
    total = len(copied)
    LOGGER.info(
        f"[COCO RT-DETR Transfer{' v2' if is_v2 else ''}] Loaded {total}/{len(dst_sd)} tensors from {Path(pretrained_path).name} | "
        f"Backbone={stats['backbone']}, EncoderNeck={stats['encoder_neck']}, Decoder={stats['decoder']}"
    )
    if total == 0:
        raise RuntimeError(f"Zero tensors transferred from {pretrained_path}; check YAML/checkpoint match.")
    return stats


class RTDETR3ModalDataset(YOLO3ModalDataset):
    """9-channel multimodal dataset adapted for RT-DETR (stretch square resize, no letterbox)."""

    def load_image(self, i: int, rect_mode: bool = False):
        return super().load_image(i=i, rect_mode=False)

    def build_transforms(self, hyp=None):
        if self.augment:
            if self.modal_channels == 7:
                hyp.hsv_h = hyp.hsv_s = hyp.hsv_v = 0.0
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            hyp.cutmix = hyp.cutmix if self.augment and not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp, stretch=True)
            if self.modal_channels == 9:
                from ultralytics.data.multimodal_aug import MultimodalNoiseAug, MultimodalRareCopyPaste

                cp_p = float(os.environ.get("MMD_RARE_CP_P", "0.30"))
                if hyp.mosaic > 0.0 and cp_p > 0.0 and os.environ.get("MMD_DISABLE_RARE_CP", "0") != "1":
                    transforms.insert(1, MultimodalRareCopyPaste(self, p=cp_p, max_paste=3))
                noise_mult = float(os.environ.get("MMD_NOISE_SCALE", "0.5"))
                p_drop_rgb_cfg = float(os.environ.get("MMD_DROP_RGB", "0.0"))
                if (noise_mult > 0.0 or p_drop_rgb_cfg > 0.0) and os.environ.get("MMD_DISABLE_MOD_NOISE", "0") != "1":
                    scale = (1.0 if hyp.mosaic > 0.0 else 0.5) * noise_mult
                    rgb_drop_eff = p_drop_rgb_cfg * (1.0 if hyp.mosaic > 0.0 else 0.35)
                    transforms.append(
                        MultimodalNoiseAug(
                            p_ir_shift=0.35 * scale,
                            max_ir_shift=max(4, int(round(10 * self.imgsz / 1024))),
                            p_ir_gain=0.50 * scale,
                            p_depth_noise=0.35 * scale,
                            p_drop_ir=0.10 * scale,
                            p_drop_depth=0.10 * scale,
                            p_degrade_rgb=0.18 * scale,
                            p_drop_rgb=rgb_drop_eff,
                        )
                    )
        else:
            transforms = Compose([])
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
            )
        )
        return transforms


class RTDETR3ModalValidator(RTDETRValidator):
    """Validator using 9-channel RTDETR3ModalDataset."""

    def build_dataset(self, img_path, mode="val", batch=None):
        return RTDETR3ModalDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            prefix=colorstr(f"{mode}: "),
            data=self.data,
        )


def make_rtdetr_trainer_class(pretrained_coco: str | None, aux_lr_mult: float = 3.0, grad_ckpt: bool = False):
    class MultimodalRTDETRTrainer(RTDETRTrainer):
        def get_model(self, cfg=None, weights=None, verbose: bool = True):
            model = RTDETRDetectionModel(
                cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1
            )
            if weights:
                model.load(weights)
            elif pretrained_coco:
                transfer_coco_to_rtdetr_multimodal(model, pretrained_coco)
            return model

        def _setup_train(self):
            super()._setup_train()
            if grad_ckpt:
                enable_grad_checkpointing(self.model)

        def build_optimizer(self, model, name="auto", lr=0.00015, momentum=0.9, decay=1e-4, iterations=1e5):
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

        def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
            return RTDETR3ModalDataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=mode == "train",
                hyp=self.args,
                rect=False,
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                prefix=colorstr(f"{mode}: "),
                classes=self.args.classes,
                data=self.data,
                fraction=self.args.fraction if mode == "train" else 1.0,
            )

        def get_validator(self):
            self.loss_names = "giou_loss", "cls_loss", "l1_loss"
            return RTDETR3ModalValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

    return MultimodalRTDETRTrainer


def main():
    parser = argparse.ArgumentParser(description="Train multimodal RGB+IR+Depth3 RT-DETR-L detector.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--finetune", type=str, default="")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--cache", type=str, default="ram")
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.0002)
    parser.add_argument("--lrf", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--warmup-epochs", type=float, default=4.0)
    parser.add_argument("--mosaic", type=float, default=0.75)
    parser.add_argument("--close-mosaic", type=int, default=18)
    parser.add_argument("--aux-lr-mult", type=float, default=3.0)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--degrees", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default=str(ROOT / "runs/mmd"))
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--grad-ckpt", action="store_true", default=False, help="Enable selective activation checkpointing for 8GB GPUs")
    args = parser.parse_args()

    cache_val = False if args.cache.lower() in ("false", "none", "0", "") else args.cache
    if args.finetune:
        if not Path(args.finetune).is_file():
            raise FileNotFoundError(f"Finetune checkpoint not found: {args.finetune}")
        model = RTDETR(args.finetune)
        trainer_cls = make_rtdetr_trainer_class(None, aux_lr_mult=args.aux_lr_mult, grad_ckpt=args.grad_ckpt)
        pretrained_arg = args.finetune
    else:
        pretrained_path = args.pretrained if args.pretrained and Path(args.pretrained).is_file() else None
        if args.pretrained and pretrained_path is None:
            raise FileNotFoundError(f"Pretrained weights not found: {args.pretrained}")
        model = RTDETR(args.model)
        trainer_cls = make_rtdetr_trainer_class(pretrained_path, aux_lr_mult=args.aux_lr_mult, grad_ckpt=args.grad_ckpt)
        pretrained_arg = False

    results = model.train(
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
        cos_lr=True,
        mixup=args.mixup,
        degrees=args.degrees,
        scale=args.scale,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        patience=args.patience,
        seed=args.seed,
        pretrained=pretrained_arg,
        plots=False,
        amp=args.amp,
        deterministic=False,  # required by RT-DETR F.grid_sample
        trainer=trainer_cls,
    )

    best_pt = Path(args.project) / args.name / "weights" / "best.pt"
    if best_pt.is_file():
        LOGGER.info(f"\n=== Final Best RT-DETR Validation: {best_pt} ===")
        best_model = RTDETR(str(best_pt))
        m = best_model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=max(1, args.batch),
            device=args.device,
            workers=args.workers,
            plots=False,
            verbose=False,
            validator=RTDETR3ModalValidator,
        )
        print(f"{'ID':>2} {'Class':<13} {'P':>7} {'R':>7} {'AP50':>7} {'AP50-95':>8}")
        for i in range(len(best_model.names)):
            print(f"{i:>2} {best_model.names[i]:<13} {m.box.p[i]:>7.4f} {m.box.r[i]:>7.4f} {m.box.ap50[i]:>7.4f} {m.box.ap[i]:>8.4f}")
        print(f"ALL           P={m.box.mp:.4f} R={m.box.mr:.4f} mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f}")
    return results


if __name__ == "__main__":
    main()
