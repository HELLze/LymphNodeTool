import os
os.environ.setdefault("KERAS_BACKEND", "torch")
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from glob import glob
from scipy.ndimage import gaussian_filter

import ln_geojson as lg  # mask -> level-0 GeoJSON conversion (shared with the app)

from pathlib import Path 
openslide_path = Path(__file__).resolve().parent / "openslide-win64-20221217" / "bin"

if hasattr(os, "add_dll_directory"):
    with os.add_dll_directory(str(openslide_path)):
        import openslide
else:
    import openslide

DEVICE = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

# =================================================================================
# 1. Architecture — hand-built PlainConvUNet matching nnU-Net's plans.json config
#    (naming mirrors nnU-Net's own module layout so state_dicts line up; verify
#    against your actual checkpoint keys — see `report_key_mismatch` below)
# =================================================================================
class ConvDropoutNormReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, conv_bias=True):
        super().__init__()
        pad = [k // 2 for k in kernel_size]
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding=pad, bias=conv_bias)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.nonlin = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x):
        return self.nonlin(self.norm(self.conv(x)))


class StackedConvBlocks(nn.Module):
    def __init__(self, num_convs, in_ch, out_ch, kernel_size, stride, conv_bias=True):
        super().__init__()
        convs = [ConvDropoutNormReLU(in_ch, out_ch, kernel_size, stride, conv_bias)]
        for _ in range(num_convs - 1):
            convs.append(ConvDropoutNormReLU(out_ch, out_ch, kernel_size, 1, conv_bias))
        self.convs = nn.Sequential(*convs)

    def forward(self, x):
        return self.convs(x)


class PlainConvEncoder(nn.Module):
    def __init__(self, in_channels, features_per_stage, n_conv_per_stage, kernel_sizes, strides, conv_bias=True):
        super().__init__()
        stages, ch = [], in_channels
        for f, n, k, s in zip(features_per_stage, n_conv_per_stage, kernel_sizes, strides):
            # nnU-Net wraps each stage in a one-element nn.Sequential (room for an
            # optional pooling op that isn't used here) -> keys are stages.i.0.*
            stages.append(nn.Sequential(StackedConvBlocks(n, ch, f, k, s, conv_bias)))
            ch = f
        self.stages = nn.Sequential(*stages)
        self.output_channels = list(features_per_stage)

    def forward(self, x):
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class UNetDecoder(nn.Module):
    def __init__(self, encoder_channels, n_conv_per_stage, kernel_sizes, strides, num_classes, conv_bias=True):
        super().__init__()
        n_enc = len(encoder_channels)
        transpconvs, stages, seg_layers = [], [], []
        for i in range(1, n_enc):
            in_ch = encoder_channels[-i]
            skip_ch = encoder_channels[-(i + 1)]
            stride = strides[-i]
            transpconvs.append(nn.ConvTranspose2d(in_ch, skip_ch, kernel_size=stride, stride=stride))
            stages.append(StackedConvBlocks(n_conv_per_stage[i - 1], skip_ch * 2, skip_ch,
                                             kernel_sizes[-(i + 1)], 1, conv_bias))
            seg_layers.append(nn.Conv2d(skip_ch, num_classes, 1))
        self.transpconvs = nn.ModuleList(transpconvs)
        self.stages = nn.ModuleList(stages)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips):
        x = skips[-1]
        for i in range(len(self.stages)):
            x = self.transpconvs[i](x)
            x = torch.cat([x, skips[-(i + 2)]], dim=1)
            x = self.stages[i](x)
        return self.seg_layers[-1](x)  # final-resolution logits only (deep supervision heads unused at inference)


class PlainConvUNet(nn.Module):
    def __init__(self, in_channels, num_classes, features_per_stage, n_conv_per_stage_enc,
                 n_conv_per_stage_dec, kernel_sizes, strides, conv_bias=True):
        super().__init__()
        self.encoder = PlainConvEncoder(in_channels, features_per_stage, n_conv_per_stage_enc,
                                         kernel_sizes, strides, conv_bias)
        self.decoder = UNetDecoder(features_per_stage, n_conv_per_stage_dec, kernel_sizes, strides,
                                    num_classes, conv_bias)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def build_model_from_plans(plans: dict, num_classes: int, in_channels: int = 3) -> PlainConvUNet:
    cfg = plans["configurations"]["2d"]
    n_stages = len(cfg["n_conv_per_stage_encoder"])
    base_f, max_f = plans_base_features(cfg), cfg["unet_max_num_features"]
    features_per_stage = [min(base_f * (2 ** i), max_f) for i in range(n_stages)]
    return PlainConvUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        features_per_stage=features_per_stage,
        n_conv_per_stage_enc=cfg["n_conv_per_stage_encoder"],
        n_conv_per_stage_dec=cfg["n_conv_per_stage_decoder"],
        kernel_sizes=cfg["conv_kernel_sizes"],
        strides=cfg["pool_op_kernel_sizes"],
        conv_bias=True,
    )


def plans_base_features(cfg):
    # nnU-Net doesn't store base_num_features explicitly in newer plans; it's implicit
    # in stage-0 features. If you have it, hardcode it here (your plans show 32).
    return 32


# =================================================================================
# 2. Checkpoint loading — one model per fold, no nnunetv2 involved
# =================================================================================
def load_fold_model(checkpoint_path: str, plans: dict, num_classes: int, device) -> nn.Module:
    model = build_model_from_plans(plans, num_classes).to(device)
    # nnU-Net checkpoints pickle a few numpy scalars alongside the tensors (training
    # metadata), which PyTorch >=2.6's default weights_only=True unpickler rejects.
    # Safe to disable here since this is your own trained checkpoint, not an
    # untrusted download.
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("network_weights", ckpt.get("state_dict", ckpt))
    # strip common wrapper prefixes if present
    state_dict = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state_dict.items()}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"[{os.path.basename(checkpoint_path)}] "
              f"{len(missing)} missing / {len(unexpected)} unexpected keys — "
              f"module naming may not match this checkpoint; inspect and adjust the "
              f"architecture class names above if these lists are non-trivial.")
        if missing:
            print("  missing (first 5):", missing[:5])
        if unexpected:
            print("  unexpected (first 5):", unexpected[:5])

    model.eval()
    return model


def load_fold_ensemble(model_dir: str, folds, checkpoint_name: str, plans: dict, num_classes: int, device):
    models = []
    for f in folds:
        ckpt_path = os.path.join(model_dir, f"fold_{f}", checkpoint_name)
        models.append(load_fold_model(ckpt_path, plans, num_classes, device))
    return models


# =================================================================================
# 3. Manual preprocessing — replicates nnU-Net's ZScoreNormalization
#    (use_mask_for_norm=False in your plans.json => per-image, per-channel z-score)
# =================================================================================
def zscore_normalize(img_chw: np.ndarray) -> np.ndarray:
    img = img_chw.astype(np.float32)
    for c in range(img.shape[0]):
        mean, std = img[c].mean(), img[c].std()
        img[c] = (img[c] - mean) / max(std, 1e-8)
    return img


# =================================================================================
# 4. Manual sliding-window inference — patchify, gaussian-blend, mirror TTA, ensemble
# =================================================================================
def gaussian_importance_map(patch_size, sigma_scale=1.0 / 8, value_scaling_factor=10.0):
    tmp = np.zeros(patch_size, dtype=np.float32)
    tmp[tuple(s // 2 for s in patch_size)] = 1.0
    gaussian = gaussian_filter(tmp, sigma=[s * sigma_scale for s in patch_size], mode="constant", cval=0)
    gaussian = gaussian / gaussian.max() * value_scaling_factor
    gaussian[gaussian == 0] = gaussian[gaussian != 0].min()
    return gaussian.astype(np.float32)


def compute_steps(image_size, patch_size, step_size):
    steps = []
    for dim in range(len(patch_size)):
        max_step_value = image_size[dim] - patch_size[dim]
        if max_step_value <= 0:
            steps.append([0])
            continue
        num_steps = int(np.ceil(max_step_value / (patch_size[dim] * step_size))) + 1
        actual_step = max_step_value / max(num_steps - 1, 1)
        steps.append([int(round(actual_step * i)) for i in range(num_steps)])
    return steps


@torch.no_grad()
def predict_patch_ensemble(patch: torch.Tensor, models, num_classes: int, use_mirroring: bool) -> np.ndarray:
    """patch: (1, C, ph, pw) on DEVICE. Returns averaged softmax probs (num_classes, ph, pw)."""
    mirror_axes = [(), (3,), (2,), (2, 3)] if use_mirroring else [()]
    acc = torch.zeros((num_classes,) + patch.shape[2:], device=patch.device)
    n = 0
    for model in models:
        for axes in mirror_axes:
            inp = torch.flip(patch, dims=axes) if axes else patch
            logits = model(inp)
            probs = F.softmax(logits, dim=1)[0]
            if axes:
                probs = torch.flip(probs, dims=[a - 1 for a in axes])  # shift dims: batch dim dropped
            acc += probs
            n += 1
    return (acc / n).cpu().numpy()


def sliding_window_ensemble_predict(image_chw: np.ndarray, models, patch_size, num_classes: int,
                                     tile_step_size=0.5, use_mirroring=True, device=DEVICE,
                                     progress_cb=None):
    """
    progress_cb: optional callable(done, total) invoked after each patch is predicted,
    so a caller (e.g. a GUI) can render a progress bar / ETA without this function
    knowing anything about how progress is displayed.
    """
    c, h, w = image_chw.shape
    pad_h = max(patch_size[0] - h, 0)
    pad_w = max(patch_size[1] - w, 0)
    img = np.pad(image_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
    _, H, W = img.shape

    steps = compute_steps((H, W), patch_size, tile_step_size)
    gauss = gaussian_importance_map(patch_size)

    agg_probs = np.zeros((num_classes, H, W), dtype=np.float32)
    agg_weight = np.zeros((H, W), dtype=np.float32)

    total_patches = len(steps[0]) * len(steps[1])
    done = 0

    for sx in steps[0]:
        for sy in steps[1]:
            patch = img[:, sx:sx + patch_size[0], sy:sy + patch_size[1]]
            patch_t = torch.from_numpy(patch[None]).to(device)
            probs = predict_patch_ensemble(patch_t, models, num_classes, use_mirroring)
            agg_probs[:, sx:sx + patch_size[0], sy:sy + patch_size[1]] += probs * gauss[None]
            agg_weight[sx:sx + patch_size[0], sy:sy + patch_size[1]] += gauss

            done += 1
            if progress_cb is not None:
                progress_cb(done, total_patches)

    agg_probs /= agg_weight[None]
    agg_probs = agg_probs[:, :h, :w]  # crop back off the padding
    return np.argmax(agg_probs, axis=0).astype(np.uint8)


# =================================================================================
# 5. Slide -> thumbnail extraction (unchanged logic, just the array-read part)
# =================================================================================
def _thumbnail_plan(svs, target_power: float):
    """Which pyramid level extract_thumbnail reads and how much it then shrinks it. Shared with
    thumbnail_size so the app can know the thumbnail's dimensions without reading any pixels."""
    magnification = int(svs.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER])
    downscale_rate = int(magnification // target_power)
    downsamples = list(enumerate(svs.level_downsamples))
    level, level_downsample = [ld for ld in downsamples if int(ld[1]) <= downscale_rate][-1]
    magn_rate = int(downscale_rate / int(level_downsample))
    level_w, level_h = svs.level_dimensions[level]
    return level, magn_rate, level_w, level_h


def thumbnail_size(svs, target_power: float):
    """(width, height) in pixels of the array extract_thumbnail returns (and so of the LN
    prediction mask), computed without reading the slide."""
    _, magn_rate, level_w, level_h = _thumbnail_plan(svs, target_power)
    if magn_rate > 1:
        return level_w // magn_rate, level_h // magn_rate
    return level_w, level_h


def extract_thumbnail(svs, target_power: float) -> np.ndarray:
    level, magn_rate, level_w, level_h = _thumbnail_plan(svs, target_power)
    region = np.array(svs.read_region((0, 0), level, (level_w, level_h)))[:, :, :3]
    if magn_rate > 1:
        region = cv2.resize(region, (level_w // magn_rate, level_h // magn_rate))
    return region  # (H, W, 3) uint8


# =================================================================================
# 5b. Prediction mask (small scale) -> QuPath GeoJSON in level-0 coordinates
# =================================================================================
LN_MIN_AREA_PX = 30       # blobs smaller than this (in prediction-mask pixels) are noise, not lymph nodes
LN_SIMPLIFY_EPS = 0.75    # Douglas-Peucker tolerance in mask pixels; trims the pixel staircase, keeps the shape


def save_ln_geojson(seg_mask: np.ndarray, svs, out_path: str,
                    min_area_px: float = LN_MIN_AREA_PX, simplify_eps: float = LN_SIMPLIFY_EPS) -> list:
    """
    seg_mask : binary mask at prediction (thumbnail) scale, nonzero = lymph node.
    svs      : the open slide - only its level-0 dimensions are used, to scale the polygons up.
    Writes a plain list of QuPath-style Feature dicts (one per LN, unique uuid "id", level-0
    [x, y] coordinates) to out_path and returns that list.
    """
    binary = (seg_mask > 0).astype(np.uint8)
    h, w = binary.shape
    w0, h0 = svs.dimensions
    features = lg.mask_to_geojson(
        binary, downsample=(w0 / w, h0 / h),
        min_area_px=min_area_px, simplify_eps=simplify_eps,
    )
    lg.save_geojson(features, out_path)
    return features


# =================================================================================
# 6. Main
# =================================================================================
if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="Run LN nnU-Net segmentation on a single WSI.")
    parser.add_argument("slide_path", help="Full path to the .svs/.tif/.tiff file to segment")
    parser.add_argument("--target-dir", default="2026SEPTT_LN", help="Output directory for the GeoJSON")
    args = parser.parse_args()

    if not os.path.isfile(args.slide_path):
        sys.exit(f"Slide not found: {args.slide_path}")

    NNUNET_MODEL_DIR = "DL_models/nnunet_LN/"
    PLANS_PATH = os.path.join(NNUNET_MODEL_DIR, "plans.json")
    FOLDS = (0, 1, 2, 3, 4)
    CHECKPOINT_NAME = "checkpoint_best.pth"
    NUM_CLASSES = 2          # <-- set from your dataset.json's "labels" (bg + how many fg classes)
    TISSUE_LABEL = 1         # <-- confirm against dataset.json
    TARGET_POWER = 0.5
    TILE_STEP_SIZE = 0.5
    USE_MIRRORING = True     # set False for ~4x speedup, small accuracy cost

    TARGET_DIR = args.target_dir
    os.makedirs(TARGET_DIR, exist_ok=True)

    with open(PLANS_PATH) as f:
        plans = json.load(f)
    patch_size = tuple(plans["configurations"]["2d"]["patch_size"])

    models = load_fold_ensemble(NNUNET_MODEL_DIR, FOLDS, CHECKPOINT_NAME, plans, NUM_CLASSES, DEVICE)

    basename = os.path.basename(args.slide_path)
    print(f"Slide {basename}")
    output_name = os.path.join(TARGET_DIR, os.path.splitext(basename)[0] + "_LN.geojson")

    svs = openslide.open_slide(args.slide_path)
    thumb = extract_thumbnail(svs, TARGET_POWER)                    # (H, W, 3) uint8
    img_chw = zscore_normalize(thumb.transpose(2, 0, 1))            # (3, H, W) float32

    seg = sliding_window_ensemble_predict(
        img_chw, models, patch_size, NUM_CLASSES,
        tile_step_size=TILE_STEP_SIZE, use_mirroring=USE_MIRRORING, device=DEVICE,
    )

    mask = (seg == TISSUE_LABEL).astype(np.uint8)
    features = save_ln_geojson(mask, svs, output_name)
    print(f"Wrote {len(features)} lymph node(s) -> {output_name}")