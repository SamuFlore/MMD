# 多模态目标检测（RGB + IR + Depth）开发交接指南

> 本仓库基于官方 `MMD_baseline` 二次开发，实现了一套完整的 **9 通道三模态融合 + 双向质量路由 (`BiCMGFuse-v2`) + 三范式 5 折集成** 方案。
> 官方 `Test1000` 排行榜得分从原始基线 **`0.19` → `0.549`（一期单折）→ `0.574`（二期 2 折）→ `0.582`（当前 5 折 10 模型）**。
>
> **数据保密提醒**：本仓库**不包含任何比赛数据、标注文件、提交包或模型权重**。请勿将 `data/`、`runs/`、`weights/`、`splits_5fold/` 或 `results.zip` 提交到任何公开或私有 Git 仓库（已在 `.gitignore` 中屏蔽）。

---

## 1. 核心改进与项目结构

### 1.1 四大核心技术升级
1. **9 通道几何编码 (`Depth3`) 与零泄漏分组 5 折划分**：
   - 将深度图编码为 3 通道 `[inv_lin, inv_log, valid_mask]`，与 `RGB(3ch) + IR(3ch)` 组成 9 通道输入（[ultralytics/data/multimodal.py](../ultralytics/data/multimodal.py)）。
   - 按视频序列前缀与帧段聚类做分层分组 5 折划分（[tools/make_splits.py](../tools/make_splits.py)），彻底杜绝相邻帧跨折泄漏。
2. **双向质量门控凸路由 `BiCMGFuse` + RGB-Dropout（正面解决 RGB 过度主导）**：
   - `BiCMGFuse`（[ultralytics/nn/modules/multimodal.py](../ultralytics/nn/modules/multimodal.py)）显式构建 4 路传感质量图 `[rgb_valid, rgb_lum, ir_valid, d_valid]`，以凸路由 `w_rgb * f_rgb + w_aux * f_aux_aligned + gamma * delta` 替代纯残差融合：正常场景下自适应融合三模态，极暗/无 RGB 场景下 `w_aux` 自动切至 `~1.0` 保持全幅检测特征输出。
   - 训练期启用互斥模态丢弃 `MMD_DROP_RGB=0.12` + 强 RGB 退化 + IR 视差/增益抖动 + 深度空洞噪声 + 稀有类同步 Copy-Paste（[ultralytics/data/multimodal_aug.py](../ultralytics/data/multimodal_aug.py)）。
   - Aux 辅助分支迁移 COCO 预训练前 4 层（`120` 个张量），并配合 **`3×` 差分学习率** 与 **`gamma` 零权重衰减**（[tools/train_mmd.py](../tools/train_mmd.py)）。
3. **小目标尺度门控 NWD 损失 & 反大目标截断**：
   - FP32 安全的尺度门控 NWD 框损失（[ultralytics/utils/loss.py](../ultralytics/utils/loss.py)），只增强微小目标（`ball/uav/boat/sign`）定位而不干扰大目标。
   - `mosaic=0.75, close_mosaic=14~16` 缓解大尺寸 `tricycle` 截断。
4. **多范式融合与推理精准对齐**：
   - 修复推理 `LetterBox pad=0.5`（单模型 `+0.051 mAP@50-95`）、`multi_label=True`、RT-DETR 单视角 + Focal-Loss 置信度幂校准（`pow=2.5, thr=0.20`）、`wbf_iou=0.77` 高 IoU 融合（[tools/predict_mmd.py](../tools/predict_mmd.py)）。
   - 训练脚本内置选择性激活检查点 `--grad-ckpt`，**8GB 显存笔记本（如 RTX 4060）也可 OOM-free 训练全尺寸 `1024px / bs=3` 模型**。

### 1.2 新增 / 修改的关键文件地图

```text
ultralytics/
├── nn/modules/multimodal.py                  # ModalInput, ModalSlice, AuxModalStem, CMGFuse(v1), BiCMGFuse(v2)
├── data/multimodal.py                        # 9通道 Depth3 读取与编码
├── data/multimodal_aug.py                    # MultimodalNoiseAug (含 p_drop_rgb) & MultimodalRareCopyPaste
├── data/dataset.py / augment.py / build.py   # 9通道 RFS 稀有类过采样与多模态增强管线
├── utils/loss.py                             # FP32 安全尺度门控 NWD 框损失
└── cfg/models/multimodal/
    ├── rgbdt-litefusion-v2-yolo26.yaml       # ★ 主力：YOLO26l-BiCMGFuse-v2 (End2End NMS-free)
    ├── rgbdt-litefusion-v2-yolo11.yaml       # ★ 互补范式2：YOLO11l-BiCMGFuse-v2 (NMS)
    ├── rgbdt-litefusion-v2-rtdetr-l.yaml     # ★ 互补范式3：RT-DETR-L-BiCMGFuse-v2 (Transformer)
    └── rgbdt-litefusion-*.yaml / midfusion-* # 一期 v1 配置（保持向后兼容）

tools/
├── make_splits.py                            # 确定性分层分组 5 折划分（seed=42，防序列泄漏）
├── train_mmd.py                              # YOLO11/YOLO26 多模态训练（COCO 迁移 + 3x Aux LR + --grad-ckpt + --finetune）
├── train_rtdetr_mmd.py                       # RT-DETR-L 多模态训练（COCO 迁移 + 3x Aux LR + --grad-ckpt + --finetune）
├── predict_mmd.py                            # 多模型/多尺度 TTA + WBF 融合推理 + 严格 results.zip 打包
├── fuse_cached_ensemble.py                   # 基于预缓存单模 TTA 预测的秒级离线 WBF 重融合
├── eval_competition.py                       # 赛题严格 mAP@50-95 (max_det=100) 评估脚本
├── eval_modality_ablation.py                 # 7 传感模式鲁棒性消融 + BiCMGFuse 路由权重诊断
├── oof_denoise.py                            # 多范式 OOF 共识标签去噪（召回漏标/清理重复/越界修复）
└── run_when_gpu_free.py                      # 共享显卡安全等待启动器
```

---

## 2. 队友快速上手（5 分钟环境复现）

### 2.1 安装依赖
```bash
python3 -m venv .venv
source .venv/bin/activate
# 按本机 CUDA 版本安装 PyTorch（示例为 CUDA 12.6）
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

### 2.2 挂接官方数据集与预训练权重
将官方 `Train2000` 和 `Test1000` 软链接（或放置）到仓库根目录 `data/` 下：
```bash
mkdir -p data weights runs/mmd
ln -s /你的路径/Train2000 data/Train2000
ln -s /你的路径/Test1000  data/Test1000
```
将 COCO 预训练权重放到 `weights/`（`yolo26l.pt`、`yolo11l.pt`、`rtdetr-l.pt`）；如果从队友网盘拷贝了我们已训好的 10 个 `best.pt`，放到 `runs/mmd/<模型名>/best.pt`。

### 2.3 生成完全一致的 5 折零泄漏划分
```bash
python tools/make_splits.py --data-root data/Train2000 --out-dir ultralytics/cfg/datasets/splits_5fold --seed 42
```
> 固定 `seed=42` 可在本机路径下复现与我们完全一致的 5 折划分。

---

## 3. 常用训练、评估与推理命令

### 3.1 训练 `BiCMGFuse-v2` 模型
- **16GB+ 显卡（如 V100/A100/4090，约 2.6–3.3h/折）**：
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=.:tools \
MMD_RFS_MAX=3 MMD_RARE_CP_P=0.40 MMD_NOISE_SCALE=0.8 MMD_DROP_RGB=0.12 \
python tools/train_mmd.py \
  --model ultralytics/cfg/models/multimodal/rgbdt-litefusion-v2-yolo26l.yaml \
  --data ultralytics/cfg/datasets/splits_5fold/fold0_ch9.yaml \
  --pretrained weights/yolo26l.pt \
  --epochs 70 --imgsz 1024 --batch 4 --workers 6 --cache ram \
  --optimizer AdamW --lr0 0.0005 --lrf 0.01 --weight-decay 0.001 --warmup-epochs 4.0 \
  --mosaic 0.75 --close-mosaic 16 --aux-lr-mult 3.0 \
  --mixup 0.0 --degrees 0.0 --scale 0.5 \
  --nwd-weight 0.25 --nwd-c 20.0 --patience 25 --seed 42 \
  --name v2_y26l_bicmg_f0_1024
```
- **8GB 显存显卡（如 RTX 4060 Laptop）**：将 `--batch 4` 改为 `--batch 3` 并追加 `--grad-ckpt`（实测 `YOLO11l-v2@1024` 峰值仅 `4.23 GB`，`YOLO26l-v2@1024` 仅 `4.27 GB`，`RT-DETR-L-v2@800` 仅 `4.76 GB`）。
- **训练 `RT-DETR-L-BiCMGFuse-v2`（注意必须加 `--no-amp` FP32 避免 grid_sample 溢出）**：
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=.:tools \
MMD_RFS_MAX=3 MMD_RARE_CP_P=0.35 MMD_NOISE_SCALE=0.8 MMD_DROP_RGB=0.10 \
python tools/train_rtdetr_mmd.py \
  --model ultralytics/cfg/models/multimodal/rgbdt-litefusion-v2-rtdetr-l.yaml \
  --data ultralytics/cfg/datasets/splits_5fold/fold0_ch9.yaml \
  --pretrained weights/rtdetr-l.pt \
  --epochs 65 --imgsz 800 --batch 4 --workers 6 --cache ram --no-amp \
  --optimizer AdamW --lr0 0.0002 --weight-decay 0.0005 --warmup-epochs 4.0 \
  --mosaic 0.75 --close-mosaic 16 --aux-lr-mult 3.0 \
  --name v2_rtdetrl_bicmg_f0_800
```

### 3.2 7 模态鲁棒性消融评估（检验无 RGB / 暗光鲁棒性）
```bash
PYTHONPATH=.:tools python tools/eval_modality_ablation.py \
  --weights runs/mmd/v2_y26l_bicmg_f0_1024/best.pt \
  --val-list ultralytics/cfg/datasets/splits_5fold/fold0_val.txt \
  --gt-dir data/Train2000/labels --imgsz 1024
```

### 3.3 多模型 TTA + WBF 集成推理并生成 `results.zip`
```bash
PYTHONPATH=.:tools python tools/predict_mmd.py \
  --weights \
    runs/mmd/v2_y26l_bicmg_f0_1024/best.pt \
    runs/mmd/v2_y26l_bicmg_f1_1024/best.pt \
    runs/mmd/v2_y26l_bicmg_f2_1024/best.pt \
    runs/mmd/v2_y26l_bicmg_f3_1024/best.pt \
    runs/mmd/v2_y26l_bicmg_f4_1024/best.pt \
    runs/mmd/v2_y11l_bicmg_f0_1280/best.pt \
    runs/mmd/fast_c_rtdetrl_lite_f0_800/best.pt \
  --model-weights 1.2 1.8 1.8 1.8 1.8 1.0 1.1 \
  --model-imgszs 1024 1024 1024 1024 1024 1280 800 \
  --source data/Test1000/visible \
  --out-dir runs/submissions/ensemble_out \
  --tta --conf 0.001 --iou 0.70 --wbf-iou 0.77 --max-det 100
```

---

## 4. 已有基准成绩与消融记录

### 4.1 排行榜演进
| 版本 | 模型组合 | 零泄漏 Fold 0 / OOF `mAP@50-95` | 官方 `Test1000` |
|---|---|---:|---:|
| 原始 Baseline | `YOLO11n` 早期 7ch | 0.1917（泄漏） | ~0.19 |
| 一期单折 | Fold 0 四模三范式 (`CMGFuse-v1`) | 0.4682 (Fold 0) | **0.549** |
| 二期 2 折 | Fold 0+1 六模 (`BiCMGFuse-v2` 62.5%) | 0.4741 (Fold 0) | **0.574** |
| **当前最佳** | **完整 5 折 `YOLO26l-v2` + `1280px` + `RT-DETR` + 一期互补 (`wbf_iou=0.77`)** | **0.4491 (2000 图单范式 OOF) / 0.4781 (Fold 0)** | **0.582** |

### 4.2 7 模态消融（Fold 0 单视角 `mAP@50-95`，`v1` vs `v2`）
| 传感模式 | `Fast-B` (`v1`) | **`v2_y26l_bicmg`** | 净提升 | `Fast-A` (`v1`) | **`v2_y11l_bicmg@1280`** |
|---|---:|---:|---:|---:|---:|
| `full` (RGB+IR+Depth) | 0.4161 | **0.4277** | **+0.0116** | 0.4096 | **0.4108** |
| `rgb_only` | 0.4122 | 0.4015 | — | 0.3964 | 0.3708 |
| **多模态净增益 (`full - rgb_only`)** | +0.0039 | **+0.0262** | **`6.7×`** | +0.0132 | **+0.0400** |
| `dark_rgb_all` (极暗噪点 RGB + IR/D) | 0.3037 | **0.3459** | **+0.0422** | 0.3083 | **0.3300** |
| **`ir_depth` (完全无 RGB)** | 0.0000 | **0.1088** | **从 0 盘活** | 0.0002 | **0.1210** |

---

## 5. 队友继续冲 `0.61–0.64+` 的最高 ROI 路线建议

当前 **`0.582`** 已经跑满了 5 折 `YOLO26l-BiCMGFuse-v2`，但另外两大互补范式目前**只有 Fold 0**：
1. **第一优先级（最高收益）**：补齐 **`RT-DETR-L-BiCMGFuse-v2`（Folds 0–4）**。目前 Transformer 范式仅有一期 Fold 0（`v1`，`0.3802` 且无 RGB=0），升级 `rgbdt-litefusion-v2-rtdetr-l.yaml` + 多折后，预期带来 `+0.015 ~ +0.025` 跨范式融合收益。
2. **第二优先级**：补齐 **`YOLO11l-BiCMGFuse-v2 @ 1024px`（Folds 0–4，`batch=4` 或 `bs=3 --grad-ckpt`）**，避免之前 `1280px bs=2` 的 BN 抖动，凑齐真正对称的三范式 5 折（`5+5+5=15` 模型）。
3. **第三优先级（标签去噪二轮精调）**：凑齐 2–3 套 5 折 OOF 后，用 `tools/oof_denoise.py --min-agree 2` 在 2000 张训练集上清洗漏标/重复/越界框生成 `Train2000_clean/labels`（验证集严格保留官方原始标签），对上述模型做 30–35 轮 `--finetune --lr0 0.00018 --mosaic 0.5 --close-mosaic 10` 精调。
4. **避坑清单（已验证踩过的坑）**：
   - 不要使用 P2 检测头（87k anchors，耗时 2× 且精度反低于 LiteFusion P3–P5）；
   - 不要在 `YOLO11/26` 上用 `batch=2`（BN 统计退化）；
   - 不要对 `RT-DETR` 做多尺度或 2-view TTA（固定网格位置编码 + 无 NMS query 双重衰减），保持原生分辨率单视角即可；
   - 保持推理 `pad_stride=0.5`、`multi_label=True`、`wbf_iou=0.77`。
