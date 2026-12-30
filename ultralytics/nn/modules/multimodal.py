"""Multimodal RGB + Infrared + Depth3 fusion modules for Ultralytics YOLO/RT-DETR.

Designed specifically to address real-world RGB-T-D sensing challenges:
1. Camera baseline parallax between RGB (ZED) and Thermal (InfiRay) -> multi-scale
   mid-level fusion with parallel large-kernel + dilated depthwise spatial alignment.
2. Modality noise (IR homography black borders, stereo depth holes, all-zero depth) ->
   explicit validity-mask-conditioned spatial & channel reliability gating.
3. Full COCO pretrained weight preservation -> near-zero-initialized residual cross-modal
   injection (ControlNet-style gamma) so pretrained RGB features are never corrupted early.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv, DWConv, autopad


class ModalInput(nn.Module):
    """Identity anchor layer that keeps the raw 9-channel input saved for multi-stream branches."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ModalSlice(nn.Module):
    """Extract a fixed channel slice [start:end] from a multimodal input tensor."""

    def __init__(self, start: int = 0, end: int = 3):
        super().__init__()
        self.start = int(start)
        self.end = int(end)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, self.start : self.end]


class AuxModalStem(nn.Module):
    """Dual 3-channel stem for Infrared (3:6) and Depth3 (6:9) with validity-aware gating.

    Both `conv_ir` and `conv_depth` accept 3 input channels so they can be directly
    initialized from COCO-pretrained RGB stem weights (`model.0`).
    """

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2, p=None, g: int = 1, d: int = 1, act: bool = True):
        super().__init__()
        self.s = s
        self.conv_ir = Conv(3, c2, k, s, autopad(k, p, d), g, d, act)
        self.conv_depth = Conv(3, c2, k, s, autopad(k, p, d), g, d, act)

        mid = max(c2 // 2, 16)
        self.gate = nn.Sequential(
            Conv(c2 * 2 + 2, mid, k=3, s=1),
            nn.Conv2d(mid, 2, kernel_size=1, bias=True),
        )
        # Mild channel recalibration after fusing IR + Depth
        c_mid = max(c2 // 4, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c_mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c2, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 9:
            raise ValueError(f"AuxModalStem expects 9 input channels (RGB+IR+Depth3), got {x.shape[1]}.")
        ir = x[:, 3:6]
        depth = x[:, 6:9]

        f_ir = self.conv_ir(ir)
        f_depth = self.conv_depth(depth)
        h, w = f_ir.shape[2], f_ir.shape[3]

        # Explicit modality validity masks pooled to feature resolution
        ir_valid = (ir.amax(dim=1, keepdim=True) > 0.01).to(f_ir.dtype)
        d_valid = (depth[:, 2:3] > 0.5).to(f_ir.dtype)
        ir_valid = F.adaptive_avg_pool2d(ir_valid, (h, w))
        d_valid = F.adaptive_avg_pool2d(d_valid, (h, w))

        # Suppress invalid border / hole responses gently
        f_ir = f_ir * (0.05 + 0.95 * ir_valid)
        f_depth = f_depth * (0.05 + 0.95 * d_valid)

        # Reliability-weighted fusion across IR and Depth
        logits = self.gate(torch.cat((f_ir, f_depth, ir_valid, d_valid), dim=1))
        # Bias logits strongly down where a modality is invalid so surviving modality dominates
        validity_bias = torch.cat((ir_valid, d_valid), dim=1).clamp(min=1e-4).log()
        weights = torch.softmax(logits + validity_bias, dim=1)

        fused = f_ir * weights[:, 0:1] + f_depth * weights[:, 1:2]
        return fused * self.se(fused)


class CMGFuse(nn.Module):
    """Cross-Modal Quality-Gated Parallax-Aligned Fusion at multi-scale pyramid levels.

    Accepts `[f_rgb, f_aux, raw_x]` where:
        f_rgb: (B, C, h, w) from the COCO-pretrained RGB backbone
        f_aux: (B, C_aux, h, w) from the Auxiliary IR+Depth encoder
        raw_x: (B, 9, H, W) raw multimodal input for exact IR/Depth validity masks

    Returns `(B, C, h, w)` enhanced feature map.
    """

    def __init__(self, c_rgb: int, c_aux: int | None = None, init_gamma: float = 0.05):
        super().__init__()
        c_aux = c_rgb if c_aux is None else c_aux
        self.in_proj = Conv(c_aux, c_rgb, k=1, s=1) if c_aux != c_rgb else nn.Identity()

        # Multi-scale spatial alignment branch to absorb RGB-IR parallax (15-30px at full res)
        self.dw_k5 = DWConv(c_rgb, c_rgb, k=5, s=1)
        self.dw_d2 = Conv(c_rgb, c_rgb, k=3, s=1, p=2, g=c_rgb, d=2)
        self.align_pw = Conv(c_rgb, c_rgb, k=1, s=1)

        # CSAA-inspired joint channel attention
        c_mid = max(c_rgb // 4, 16)
        self.ch_mlp = nn.Sequential(
            nn.Conv2d(c_rgb * 2, c_mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_rgb * 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # Validity-aware spatial reliability gate (lightweight, memory-efficient)
        s_mid = max(c_rgb // 8, 16)
        self.spatial_rgb = Conv(c_rgb, s_mid, k=1, s=1)
        self.spatial_aux = Conv(c_rgb, s_mid, k=1, s=1)
        self.spatial_head = nn.Sequential(
            Conv(s_mid * 2 + 2, s_mid, k=3, s=1),
            nn.Conv2d(s_mid, 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # Residual fusion projection + near-zero learnable residual scale
        self.out_proj = Conv(c_rgb, c_rgb, k=1, s=1)
        self.gamma = nn.Parameter(torch.full((1, c_rgb, 1, 1), float(init_gamma)))

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        f_rgb, f_aux, raw_x = inputs
        h, w = f_rgb.shape[2], f_rgb.shape[3]

        f_aux = self.in_proj(f_aux)
        if f_aux.shape[2:] != (h, w):
            f_aux = F.interpolate(f_aux, size=(h, w), mode="bilinear", align_corners=False)

        # 1. Parallax-tolerant spatial alignment on auxiliary features
        f_aux_aligned = self.align_pw(self.dw_k5(f_aux) + self.dw_d2(f_aux))

        # 2. Downsampled IR & Depth validity masks
        ir_valid = F.adaptive_avg_pool2d((raw_x[:, 3:6].amax(dim=1, keepdim=True) > 0.01).to(f_rgb.dtype), (h, w))
        d_valid = F.adaptive_avg_pool2d((raw_x[:, 8:9] > 0.5).to(f_rgb.dtype), (h, w))
        aux_valid = torch.maximum(ir_valid, d_valid)

        # 3. Cross-modal channel recalibration (deterministic mean + amax, zero full-size 2C concat!)
        d_rgb = f_rgb.mean(dim=(2, 3), keepdim=True) + f_rgb.amax(dim=(2, 3), keepdim=True)
        d_aux = f_aux_aligned.mean(dim=(2, 3), keepdim=True) + f_aux_aligned.amax(dim=(2, 3), keepdim=True)
        g_rgb, g_aux = self.ch_mlp(torch.cat((d_rgb, d_aux), dim=1)).chunk(2, dim=1)
        f_rgb_c = f_rgb * g_rgb
        f_aux_c = f_aux_aligned * g_aux

        # 4. Quality-aware spatial gating (operates in low-dim s_mid space for low VRAM at P2!)
        s_in = torch.cat((self.spatial_rgb(f_rgb_c), self.spatial_aux(f_aux_c), ir_valid, d_valid), dim=1)
        s_rgb, s_aux = self.spatial_head(s_in).chunk(2, dim=1)
        s_aux = s_aux * (0.05 + 0.95 * aux_valid)

        # 5. Residual injection preserving pretrained RGB features at epoch 0
        delta = self.out_proj(f_aux_c * s_aux + f_rgb_c * s_rgb)
        return f_rgb + self.gamma * delta


class BiCMGFuse(nn.Module):
    """Bidirectional Quality-Gated Multimodal Fusion (RGB <-> IR+Depth3).

    Fixes the RGB-dominance bottleneck of pure residual fusion:
    1. Computes explicit 3-modal quality maps (RGB validity & luminance, IR validity, Depth validity).
    2. Performs quality-biased convex routing `w_rgb * f_rgb + w_aux * f_aux_aligned` (w_rgb + w_aux = 1):
       - When RGB + Aux are both clean, initializes near (0.80 RGB, 0.20 Aux) to preserve COCO neck
         semantics while giving the Aux branch strong gradient flow from Epoch 1.
       - When RGB is missing, pitch-black, or severely degraded, `w_aux` swings smoothly up to ~1.0,
         delivering FULL 1.0x feature amplitude from IR+Depth directly into the PANet/Transformer neck!
       - When IR & Depth are both absent, `w_rgb` swings smoothly to ~1.0 for lossless RGB fallback.
    3. Adds a synergistic cross-modal interaction residual scaled by zero-WD learnable `gamma`.
    """

    def __init__(self, c_rgb: int, c_aux: int | None = None, init_gamma: float = 0.15):
        super().__init__()
        c_aux = c_rgb if c_aux is None else c_aux
        self.in_proj = Conv(c_aux, c_rgb, k=1, s=1) if c_aux != c_rgb else nn.Identity()

        # Multi-scale spatial alignment branch to absorb RGB-IR camera baseline parallax
        self.dw_k5 = DWConv(c_rgb, c_rgb, k=5, s=1)
        self.dw_d2 = Conv(c_rgb, c_rgb, k=3, s=1, p=2, g=c_rgb, d=2)
        self.align_pw = Conv(c_rgb, c_rgb, k=1, s=1)

        # Cross-modal channel attention (deterministic mean + amax)
        c_mid = max(c_rgb // 4, 16)
        self.ch_mlp = nn.Sequential(
            nn.Conv2d(c_rgb * 2, c_mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_rgb * 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # Shared low-dim spatial context + explicit 4-map sensor quality (rgb_valid, rgb_lum, ir_valid, d_valid)
        s_mid = max(c_rgb // 8, 16)
        self.spatial_rgb = Conv(c_rgb, s_mid, k=1, s=1)
        self.spatial_aux = Conv(c_rgb, s_mid, k=1, s=1)
        self.spatial_trunk = Conv(s_mid * 2 + 4, s_mid, k=3, s=1)

        # Bidirectional convex modality router: outputs [logit_rgb, logit_aux]
        self.mix_head = nn.Conv2d(s_mid, 2, kernel_size=1, bias=True)
        with torch.no_grad():
            self.mix_head.bias[0] = 1.4  # softmax([1.4, 0.0]) ≈ [0.80, 0.20] when both valid
            self.mix_head.bias[1] = 0.0

        # Synergistic spatial interaction gate
        self.spatial_head = nn.Sequential(
            nn.Conv2d(s_mid, 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = Conv(c_rgb, c_rgb, k=1, s=1)
        self.gamma = nn.Parameter(torch.full((1, c_rgb, 1, 1), float(init_gamma)))

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        f_rgb, f_aux, raw_x = inputs
        h, w = f_rgb.shape[2], f_rgb.shape[3]
        dtype = f_rgb.dtype

        f_aux = self.in_proj(f_aux)
        if f_aux.shape[2:] != (h, w):
            f_aux = F.interpolate(f_aux, size=(h, w), mode="bilinear", align_corners=False)

        # 1. Parallax-tolerant spatial alignment on auxiliary IR+Depth features
        f_aux_aligned = self.align_pw(self.dw_k5(f_aux) + self.dw_d2(f_aux))

        # 2. Explicit 3-modal sensor quality & validity maps
        rgb_raw = raw_x[:, 0:3]
        rgb_valid = F.adaptive_avg_pool2d((rgb_raw.amax(dim=1, keepdim=True) > 0.02).to(dtype), (h, w))
        rgb_lum = F.adaptive_avg_pool2d(rgb_raw.mean(dim=1, keepdim=True).to(dtype), (h, w))
        ir_valid = F.adaptive_avg_pool2d((raw_x[:, 3:6].amax(dim=1, keepdim=True) > 0.01).to(dtype), (h, w))
        d_valid = F.adaptive_avg_pool2d((raw_x[:, 8:9] > 0.5).to(dtype), (h, w))
        aux_valid = torch.maximum(ir_valid, d_valid)

        # 3. Cross-modal channel recalibration
        d_rgb = f_rgb.mean(dim=(2, 3), keepdim=True) + f_rgb.amax(dim=(2, 3), keepdim=True)
        d_aux = f_aux_aligned.mean(dim=(2, 3), keepdim=True) + f_aux_aligned.amax(dim=(2, 3), keepdim=True)
        g_rgb, g_aux = self.ch_mlp(torch.cat((d_rgb, d_aux), dim=1)).chunk(2, dim=1)
        f_rgb_c = f_rgb * g_rgb
        f_aux_c = f_aux_aligned * g_aux

        # 4. Bidirectional quality-gated convex routing (full 1.0x amplitude when RGB or Aux is dropped!)
        s_feat = self.spatial_trunk(
            torch.cat((self.spatial_rgb(f_rgb_c), self.spatial_aux(f_aux_c), rgb_valid, rgb_lum, ir_valid, d_valid), dim=1)
        )
        mix_logits = self.mix_head(s_feat).float()
        val_bias = torch.cat((rgb_valid, aux_valid), dim=1).float().clamp(min=1e-4).log()
        w_mix = torch.softmax(mix_logits + val_bias, dim=1).to(dtype)
        w_rgb, w_aux = w_mix[:, 0:1], w_mix[:, 1:2]

        base = f_rgb * w_rgb + f_aux_aligned * w_aux

        # 5. Synergistic cross-modal residual
        s_rgb, s_aux = self.spatial_head(s_feat).chunk(2, dim=1)
        s_rgb = s_rgb * (0.05 + 0.95 * rgb_valid)
        s_aux = s_aux * (0.05 + 0.95 * aux_valid)
        delta = self.out_proj(f_rgb_c * s_rgb + f_aux_c * s_aux)
        return base + self.gamma * delta
