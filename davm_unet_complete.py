"""
DAVM-UNet: 面向无人机水稻病害图像分割的完整 PyTorch 程序。

程序覆盖模型、数据读取、训练、验证、测试和单图/文件夹推理。
默认类别数为 4，对应背景、稻瘟病、褐斑病、纹枯病。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    selective_scan_fn = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_EXTS = {".png", ".bmp", ".tif", ".tiff"}


def set_seed(seed: int) -> None:
    """固定随机种子，便于复现实验。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def image_to_tensor(image: Image.Image) -> Tensor:
    """RGB 图像转为 [0,1] 范围的 CHW 张量。"""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def mask_to_tensor(mask: Image.Image, num_classes: int) -> Tensor:
    """掩膜转为类别索引张量，二分类 0/255 掩膜会自动映射为 0/1。"""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if num_classes == 2 and arr.max() > 1:
        arr = (arr > 0).astype(np.int64)
    else:
        arr = arr.astype(np.int64)
    return torch.from_numpy(arr)


def resize_pair(
    image: Image.Image,
    mask: Image.Image,
    image_size: int,
) -> Tuple[Image.Image, Image.Image]:
    image = image.resize((image_size, image_size), Image.BILINEAR)
    mask = mask.resize((image_size, image_size), Image.NEAREST)
    return image, mask


def augment_pair(image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
    """论文中的训练集增强：旋转、水平/垂直翻转、亮度扰动和高斯噪声。"""
    angle = random.uniform(-30.0, 30.0)
    image = image.rotate(angle, resample=Image.BILINEAR)
    mask = mask.rotate(angle, resample=Image.NEAREST)

    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    brightness = random.uniform(0.8, 1.2)
    image = ImageEnhance.Brightness(image).enhance(brightness)

    arr = np.asarray(image, dtype=np.float32) / 255.0
    noise = np.random.normal(0.0, 0.01, arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    image = Image.fromarray((arr * 255.0).astype(np.uint8))
    return image, mask


def find_image_mask_pairs(root: Path, split: str) -> List[Tuple[Path, Path]]:
    """读取 data_root/split/images 与 data_root/split/masks 中的配对文件。"""
    image_dir = root / split / "images"
    mask_dir = root / split / "masks"
    if not image_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(
            f"缺少目录：{image_dir} 或 {mask_dir}。"
            "请按 train/val/test 分割后放置 images 与 masks。"
        )

    masks: Dict[str, Path] = {}
    for path in mask_dir.iterdir():
        if path.suffix.lower() in MASK_EXTS:
            masks[path.stem] = path

    pairs: List[Tuple[Path, Path]] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        mask_path = masks.get(image_path.stem)
        if mask_path is None:
            raise FileNotFoundError(f"找不到图像 {image_path.name} 对应的掩膜。")
        pairs.append((image_path, mask_path))

    if not pairs:
        raise RuntimeError(f"{image_dir} 中没有可用图像。")
    return pairs


def read_split_csv(csv_path: Path, split: str) -> List[Tuple[Path, Path]]:
    """读取包含 image,mask,split 三列的 CSV 分割文件。"""
    pairs: List[Tuple[Path, Path]] = []
    base = csv_path.parent
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image", "mask", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV 必须包含 image、mask、split 三列。")
        for row in reader:
            if row["split"] != split:
                continue
            image = Path(row["image"])
            mask = Path(row["mask"])
            pairs.append((image if image.is_absolute() else base / image,
                          mask if mask.is_absolute() else base / mask))
    if not pairs:
        raise RuntimeError(f"CSV 中没有 split={split} 的样本。")
    return pairs


class RiceDiseaseDataset(Dataset):
    """无人机水稻病害分割数据集。"""

    def __init__(
        self,
        data_root: Path,
        split: str,
        image_size: int,
        num_classes: int,
        augment: bool,
        repeat_factor: int = 1,
        split_csv: Optional[Path] = None,
    ) -> None:
        self.split = split
        self.image_size = image_size
        self.num_classes = num_classes
        self.augment = augment
        self.repeat_factor = max(1, repeat_factor)
        if split_csv is None:
            self.pairs = find_image_mask_pairs(data_root, split)
        else:
            self.pairs = read_split_csv(split_csv, split)

    def __len__(self) -> int:
        return len(self.pairs) * self.repeat_factor

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        image_path, mask_path = self.pairs[index % len(self.pairs)]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)
        image, mask = resize_pair(image, mask, self.image_size)
        if self.augment:
            image, mask = augment_pair(image, mask)
        return image_to_tensor(image), mask_to_tensor(mask, self.num_classes)


class DropPath(nn.Module):
    """随机深度层。默认 drop_prob=0 时不改变网络。"""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask / keep_prob


class PatchEmbed(nn.Module):
    """Patch Partition & Embedding：4 倍下采样并映射到 C 维特征。"""

    def __init__(self, in_channels: int, out_channels: int, patch_size: int = 4) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        return self.norm(x)


class PatchMerging(nn.Module):
    """Patch Merging：将空间尺寸减半，并把通道映射到下一阶段维度。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_channels * 4)
        self.reduction = nn.Linear(in_channels * 4, out_channels, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, h, w, c = x.shape
        if h % 2 == 1 or w % 2 == 1:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
            b, h, w, c = x.shape

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = self.norm(x)
        return self.reduction(x)


class PatchExpand(nn.Module):
    """Patch Expanding：像素重排式上采样，保持论文中的 patch 扩展形式。"""

    def __init__(self, in_channels: int, out_channels: int, scale: int = 2) -> None:
        super().__init__()
        self.scale = scale
        self.out_channels = out_channels
        self.expand = nn.Linear(in_channels, out_channels * scale * scale, bias=False)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        b, h, w, _ = x.shape
        x = self.expand(x)
        s = self.scale
        x = x.view(b, h, w, s, s, self.out_channels)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, h * s, w * s, self.out_channels)
        return self.norm(x)


class DepthwiseConvNHWC(nn.Module):
    """NHWC 特征上的深度卷积。"""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.conv(x)
        return x.permute(0, 2, 3, 1).contiguous()


class SEGate(nn.Module):
    """SE 通道注意力，用于 CSVSS 的通道重标定。"""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        y = x.permute(0, 3, 1, 2).contiguous()
        y = F.adaptive_avg_pool2d(y, 1)
        y = F.relu(self.fc1(y), inplace=True)
        y = torch.sigmoid(self.fc2(y))
        return y.permute(0, 2, 3, 1).contiguous()


class SpatialGate(nn.Module):
    """CBAM 空间注意力，用于强调病斑相关区域。"""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding)

    def forward(self, x: Tensor) -> Tensor:
        y = x.permute(0, 3, 1, 2).contiguous()
        avg = torch.mean(y, dim=1, keepdim=True)
        max_value = torch.max(y, dim=1, keepdim=True).values
        gate = torch.sigmoid(self.conv(torch.cat([avg, max_value], dim=1)))
        return gate.permute(0, 2, 3, 1).contiguous()


class ChannelSpatialAttention(nn.Module):
    """CSVSS 中的通道-空间注意力分支，输出可广播的门控权重。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel_gate = SEGate(channels)
        self.spatial_gate = SpatialGate(kernel_size=7)

    def forward(self, x: Tensor) -> Tensor:
        channel = self.channel_gate(x)
        spatial = self.spatial_gate(x * channel)
        return channel * spatial


class SelectiveScan2D(nn.Module):
    """
    SS2D：沿横向、纵向及其反向进行四方向选择性扫描。

    若环境安装了 mamba-ssm，会优先使用 CUDA selective scan；
    否则使用纯 PyTorch 参考实现，适合小尺寸调试。
    """

    def __init__(
        self,
        channels: int,
        state_dim: int = 16,
        dt_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.state_dim = state_dim
        self.dt_rank = dt_rank or max(1, math.ceil(channels / 16))
        k = 4

        self.x_proj_weight = nn.Parameter(
            torch.empty(k, self.dt_rank + 2 * state_dim, channels)
        )
        self.dt_proj_weight = nn.Parameter(torch.empty(k, channels, self.dt_rank))
        self.dt_proj_bias = nn.Parameter(torch.zeros(k, channels))

        base = torch.arange(1, state_dim + 1, dtype=torch.float32)
        self.a_log = nn.Parameter(torch.log(base).repeat(k, channels, 1))
        self.d_skip = nn.Parameter(torch.ones(k, channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.x_proj_weight)
        nn.init.xavier_uniform_(self.dt_proj_weight)
        nn.init.constant_(self.dt_proj_bias, -2.0)

    def _make_sequences(self, x: Tensor) -> Tensor:
        b, h, w, c = x.shape
        x_chw = x.permute(0, 3, 1, 2).contiguous()
        horizontal = x_chw.flatten(2)
        vertical = x_chw.transpose(2, 3).contiguous().flatten(2)
        seq = torch.stack([horizontal, vertical], dim=1)
        seq = torch.cat([seq, torch.flip(seq, dims=[-1])], dim=1)
        return seq

    def _scan_reference(self, u: Tensor, dt: Tensor, b_param: Tensor, c_param: Tensor) -> Tensor:
        """纯 PyTorch selective scan，公式清晰但速度较慢。"""
        batch, directions, channels, length = u.shape
        state_dim = self.state_dim
        a = -torch.exp(self.a_log).to(dtype=u.dtype, device=u.device)
        d = self.d_skip.to(dtype=u.dtype, device=u.device)
        delta = F.softplus(dt + self.dt_proj_bias[None, :, :, None])

        state = u.new_zeros(batch, directions, channels, state_dim)
        outputs: List[Tensor] = []
        for t in range(length):
            delta_t = delta[..., t].unsqueeze(-1)
            u_t = u[..., t].unsqueeze(-1)
            b_t = b_param[..., t].unsqueeze(2)
            c_t = c_param[..., t].unsqueeze(2)
            state = torch.exp(delta_t * a.unsqueeze(0)) * state + delta_t * b_t * u_t
            y_t = torch.sum(state * c_t, dim=-1) + d.unsqueeze(0) * u[..., t]
            outputs.append(y_t)
        return torch.stack(outputs, dim=-1)

    def _scan_mamba(self, u: Tensor, dt: Tensor, b_param: Tensor, c_param: Tensor) -> Tensor:
        if selective_scan_fn is None:
            raise RuntimeError("mamba-ssm 未安装。")
        batch, directions, channels, length = u.shape
        u_flat = u.reshape(batch, directions * channels, length)
        dt_flat = dt.reshape(batch, directions * channels, length)
        a = -torch.exp(self.a_log).reshape(directions * channels, self.state_dim)
        d = self.d_skip.reshape(directions * channels)
        dt_bias = self.dt_proj_bias.reshape(directions * channels)
        out = selective_scan_fn(
            u_flat,
            dt_flat,
            a,
            b_param,
            c_param,
            d,
            z=None,
            delta_bias=dt_bias,
            delta_softplus=True,
            return_last_state=False,
        )
        return out.reshape(batch, directions, channels, length)

    def forward(self, x: Tensor) -> Tensor:
        b, h, w, c = x.shape
        seq = self._make_sequences(x)
        proj = torch.einsum("bkcl,krc->bkrl", seq, self.x_proj_weight)
        dt, b_param, c_param = torch.split(
            proj,
            [self.dt_rank, self.state_dim, self.state_dim],
            dim=2,
        )
        dt = torch.einsum("bkrl,kcr->bkcl", dt, self.dt_proj_weight)

        try:
            scanned = self._scan_mamba(seq, dt, b_param, c_param)
        except Exception:
            if h * w > 4096:
                raise RuntimeError(
                    "当前未检测到可用的 mamba-ssm selective_scan，"
                    "大尺寸训练请先安装环境文件中的可选 CUDA 加速依赖。"
                )
            scanned = self._scan_reference(seq, dt, b_param, c_param)

        y0 = scanned[:, 0]
        y1 = scanned[:, 2].flip(dims=[-1])
        y2 = scanned[:, 1].view(b, c, w, h).transpose(2, 3).contiguous().flatten(2)
        y3 = (
            scanned[:, 3]
            .flip(dims=[-1])
            .view(b, c, w, h)
            .transpose(2, 3)
            .contiguous()
            .flatten(2)
        )
        y = y0 + y1 + y2 + y3
        y = y.transpose(1, 2).contiguous().view(b, h, w, c)
        return y


class CSVSSBlock(nn.Module):
    """Channel-Spatial VSS：VSS 主分支与 SE/CBAM 注意力分支相乘后残差输出。"""

    def __init__(
        self,
        channels: int,
        state_dim: int = 16,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        inner_channels = channels * 2
        self.norm1 = nn.LayerNorm(channels)
        self.linear_c1 = nn.Linear(channels, inner_channels)
        self.dwconv = DepthwiseConvNHWC(inner_channels, kernel_size=3)
        self.act = nn.SiLU()
        self.ss2d = SelectiveScan2D(inner_channels, state_dim=state_dim)
        self.norm2 = nn.LayerNorm(inner_channels)
        self.attention = ChannelSpatialAttention(channels)
        self.gate_proj = nn.Linear(channels, inner_channels)
        self.linear_c3 = nn.Linear(inner_channels, channels)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        y = self.norm1(x)
        y = self.linear_c1(y)
        y = self.dwconv(y)
        y = self.act(y)
        y = self.ss2d(y)
        y = self.norm2(y)
        gate = torch.sigmoid(self.gate_proj(self.attention(x)))
        y = y * gate
        y = self.linear_c3(y)
        return residual + self.drop_path(y)


class CSVSSStage(nn.Module):
    """一个编码阶段，由若干 CSVSSBlock 组成。论文结构图中每阶段为 CSVSS x2。"""

    def __init__(
        self,
        channels: int,
        depth: int,
        state_dim: int,
        drop_path_rates: Sequence[float],
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                CSVSSBlock(channels, state_dim=state_dim, drop_path=drop_path_rates[i])
                for i in range(depth)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class ConvNormAct(nn.Module):
    """MSA 中使用的卷积、归一化和激活组合。"""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class MultiScaleAttention(nn.Module):
    """MSA：空洞率 [3,5,7,9] 的多尺度上下文聚合与空间注意力。"""

    def __init__(self, channels: int, dilation_rates: Sequence[int] = (3, 5, 7, 9)) -> None:
        super().__init__()
        self.branches = nn.ModuleList([ConvNormAct(channels, rate) for rate in dilation_rates])
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.out_conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        y = x.permute(0, 3, 1, 2).contiguous()
        multi_scale = torch.stack([branch(y) for branch in self.branches], dim=0).mean(dim=0)
        avg_map = torch.mean(multi_scale, dim=1, keepdim=True)
        max_map = torch.max(multi_scale, dim=1, keepdim=True).values
        spatial = torch.sigmoid(self.spatial_conv(torch.cat([avg_map, max_map], dim=1)))
        out = self.out_conv(multi_scale * spatial)
        return out.permute(0, 2, 3, 1).contiguous()


class CSFF(nn.Module):
    """Channel-Spatial Feature Fusion：可学习跳连权重的编码器-解码器特征融合。"""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.encoder_path = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.decoder_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        hidden = max(channels // 8, 4)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.mix_logits = nn.Parameter(torch.zeros(2))
        self.out_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.out_act = nn.GELU()

    def forward(self, encoder_feature: Tensor, decoder_feature: Tensor) -> Tensor:
        enc = encoder_feature.permute(0, 3, 1, 2).contiguous()
        dec = decoder_feature.permute(0, 3, 1, 2).contiguous()
        if enc.shape[-2:] != dec.shape[-2:]:
            enc = F.interpolate(enc, size=dec.shape[-2:], mode="bilinear", align_corners=False)

        enc = self.encoder_path(enc)
        dec = self.decoder_proj(dec)
        att = self.attention(dec)
        enc = enc * att

        weights = torch.softmax(self.mix_logits, dim=0)
        fused = weights[0] * enc + weights[1] * dec
        fused = self.out_act(self.out_conv(fused))
        return fused.permute(0, 2, 3, 1).contiguous()


class DAVMUNet(nn.Module):
    """ DAVM-UNet 主体网络。"""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 4,
        base_dim: int = 144,
        depths: Sequence[int] = (2, 2, 2, 2),
        state_dim: int = 16,
        drop_path_rate: float = 0.0,
        csff_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(depths) != 4:
            raise ValueError("depths 必须包含四个阶段的深度。")

        dims = [base_dim, base_dim * 2, base_dim * 3, base_dim * 4]
        self.num_classes = num_classes
        self.patch_embed = PatchEmbed(in_channels, dims[0], patch_size=4)

        total_depth = sum(depths)
        dpr = torch.linspace(0, drop_path_rate, total_depth).tolist()
        cursor = 0
        self.stages = nn.ModuleList()
        for i, depth in enumerate(depths):
            rates = dpr[cursor:cursor + depth]
            cursor += depth
            self.stages.append(CSVSSStage(dims[i], depth, state_dim, rates))

        self.downsamples = nn.ModuleList(
            [
                PatchMerging(dims[0], dims[1]),
                PatchMerging(dims[1], dims[2]),
                PatchMerging(dims[2], dims[3]),
            ]
        )
        self.msa = MultiScaleAttention(dims[3], dilation_rates=(3, 5, 7, 9))

        self.up1 = PatchExpand(dims[3], dims[2], scale=2)
        self.csff1 = CSFF(dims[2], dropout=csff_dropout)
        self.up2 = PatchExpand(dims[2], dims[1], scale=2)
        self.csff2 = CSFF(dims[1], dropout=csff_dropout)
        self.up3 = PatchExpand(dims[1], dims[0], scale=2)
        self.csff3 = CSFF(dims[0], dropout=csff_dropout)
        self.final_expand = PatchExpand(dims[0], dims[0], scale=4)
        self.head = nn.Conv2d(dims[0], num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.patch_embed(x)
        skips: List[Tensor] = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            skips.append(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)

        x = self.msa(skips[-1])
        x = self.up1(x)
        x = self.csff1(skips[2], x)
        x = self.up2(x)
        x = self.csff2(skips[1], x)
        x = self.up3(x)
        x = self.csff3(skips[0], x)
        x = self.final_expand(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return self.head(x)


class DiceCELoss(nn.Module):
    """交叉熵损失与 Dice 损失的混合损失。"""

    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        ignore_index: int = 255,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        ce_loss = self.ce(logits, target)
        valid = target != self.ignore_index
        safe_target = target.clamp(0, self.num_classes - 1)
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(safe_target, num_classes=self.num_classes).permute(0, 3, 1, 2)
        one_hot = one_hot.to(dtype=probs.dtype)
        valid = valid.unsqueeze(1).to(dtype=probs.dtype)
        probs = probs * valid
        one_hot = one_hot * valid

        dims = (0, 2, 3)
        inter = torch.sum(probs * one_hot, dim=dims)
        denom = torch.sum(probs + one_hot, dim=dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class SegmentationMetrics:
    """根据混淆矩阵计算 PA、Precision、Recall、DSC 和 mIoU。"""

    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, logits: Tensor, target: Tensor) -> None:
        pred = torch.argmax(logits, dim=1).detach().cpu().numpy().reshape(-1)
        label = target.detach().cpu().numpy().reshape(-1)
        valid = label != self.ignore_index
        pred = pred[valid]
        label = label[valid]
        in_range = (label >= 0) & (label < self.num_classes)
        pred = pred[in_range]
        label = label[in_range]
        index = self.num_classes * label + pred
        hist = np.bincount(index, minlength=self.num_classes ** 2)
        self.confusion += hist.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, float]:
        hist = self.confusion.astype(np.float64)
        tp = np.diag(hist)
        total = hist.sum()
        pred_sum = hist.sum(axis=0)
        label_sum = hist.sum(axis=1)
        union = pred_sum + label_sum - tp
        pa = tp.sum() / total if total > 0 else 0.0
        precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
        recall = np.divide(tp, label_sum, out=np.zeros_like(tp), where=label_sum > 0)
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
        dice = np.divide(2 * tp, pred_sum + label_sum, out=np.zeros_like(tp), where=(pred_sum + label_sum) > 0)
        return {
            "PA": float(pa),
            "Precision": float(np.mean(precision)),
            "Recall": float(np.mean(recall)),
            "DSC": float(np.mean(dice)),
            "mIoU": float(np.mean(iou)),
        }


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """线性 warmup 后接余弦退火。"""

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def create_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    data_root = Path(args.data_root)
    split_csv = Path(args.split_csv) if args.split_csv else None
    train_set = RiceDiseaseDataset(
        data_root=data_root,
        split="train",
        image_size=args.image_size,
        num_classes=args.num_classes,
        augment=True,
        repeat_factor=args.repeat_factor,
        split_csv=split_csv,
    )
    val_set = RiceDiseaseDataset(
        data_root=data_root,
        split="val",
        image_size=args.image_size,
        num_classes=args.num_classes,
        augment=False,
        repeat_factor=1,
        split_csv=split_csv,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def build_model(args: argparse.Namespace) -> DAVMUNet:
    return DAVMUNet(
        in_channels=3,
        num_classes=args.num_classes,
        base_dim=args.base_dim,
        depths=tuple(args.depths),
        state_dim=args.state_dim,
        drop_path_rate=args.drop_path_rate,
        csff_dropout=args.csff_dropout,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 1.0,
    num_classes: int = 4,
) -> Tuple[float, Dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    metrics = SegmentationMetrics(num_classes=num_classes)
    loss_sum = 0.0
    sample_count = 0

    pbar = tqdm(loader, leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        else:
            with torch.no_grad():
                logits = model(images)
                loss = criterion(logits, masks)

        batch_size = images.size(0)
        loss_sum += loss.item() * batch_size
        sample_count += batch_size
        metrics.update(logits, masks)
        pbar.set_postfix(loss=f"{loss_sum / max(sample_count, 1):.4f}")

    return loss_sum / max(sample_count, 1), metrics.compute()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    args: argparse.Namespace,
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "config": vars(args),
        },
        path,
    )


def train_one_seed(args: argparse.Namespace, seed: int) -> Dict[str, float]:
    set_seed(seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = build_model(args).to(device)
    criterion = DiceCELoss(num_classes=args.num_classes)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    train_loader, val_loader = create_loaders(args)

    run_dir = Path(args.output_dir) / f"seed_{seed}"
    ensure_dir(run_dir)
    log_path = run_dir / "train_log.csv"
    best_miou = -1.0
    bad_epochs = 0

    with log_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "lr",
                "train_loss",
                "val_loss",
                "PA",
                "Precision",
                "Recall",
                "DSC",
                "mIoU",
            ],
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            train_loss, _ = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer=optimizer,
                grad_clip=args.grad_clip,
                num_classes=args.num_classes,
            )
            val_loss, val_metrics = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                optimizer=None,
                grad_clip=args.grad_clip,
                num_classes=args.num_classes,
            )
            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **val_metrics,
            }
            writer.writerow(row)
            f.flush()

            elapsed = time.time() - start
            print(
                f"seed={seed} epoch={epoch:03d} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_mIoU={val_metrics['mIoU']:.4f} time={elapsed:.1f}s"
            )

            if val_metrics["mIoU"] > best_miou:
                best_miou = val_metrics["mIoU"]
                bad_epochs = 0
                save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, val_metrics, args)
            else:
                bad_epochs += 1

            if bad_epochs >= args.patience:
                print(f"验证集 mIoU 连续 {args.patience} 个 epoch 未提升，停止训练。")
                break

    summary_path = run_dir / "best_metrics.json"
    best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(best_ckpt["metrics"], f, indent=2, ensure_ascii=False)
    return best_ckpt["metrics"]


def train(args: argparse.Namespace) -> None:
    all_metrics: List[Dict[str, float]] = []
    for seed in args.seeds:
        metrics = train_one_seed(args, seed)
        all_metrics.append(metrics)

    if len(all_metrics) > 1:
        keys = all_metrics[0].keys()
        summary = {}
        for key in keys:
            values = np.array([m[key] for m in all_metrics], dtype=np.float64)
            summary[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
        out_path = Path(args.output_dir) / "multi_seed_summary.json"
        ensure_dir(out_path.parent)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


def load_checkpoint_model(args: argparse.Namespace, checkpoint: Path, device: torch.device) -> DAVMUNet:
    ckpt = torch.load(checkpoint, map_location=device)
    config = ckpt.get("config", {})
    args.base_dim = int(config.get("base_dim", args.base_dim))
    args.state_dim = int(config.get("state_dim", args.state_dim))
    args.num_classes = int(config.get("num_classes", args.num_classes))
    args.depths = list(config.get("depths", args.depths))
    model = build_model(args).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_checkpoint_model(args, Path(args.checkpoint), device)
    criterion = DiceCELoss(num_classes=args.num_classes)
    split_csv = Path(args.split_csv) if args.split_csv else None
    dataset = RiceDiseaseDataset(
        data_root=Path(args.data_root),
        split=args.eval_split,
        image_size=args.image_size,
        num_classes=args.num_classes,
        augment=False,
        repeat_factor=1,
        split_csv=split_csv,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    loss, metrics = run_epoch(
        model,
        loader,
        criterion,
        device,
        optimizer=None,
        grad_clip=args.grad_clip,
        num_classes=args.num_classes,
    )
    result = {"loss": loss, **metrics}
    print(json.dumps(result, indent=2, ensure_ascii=False))


def make_palette(num_classes: int) -> List[int]:
    colors = [
        (0, 0, 0),
        (255, 0, 0),
        (0, 180, 0),
        (0, 90, 255),
        (255, 180, 0),
        (180, 0, 255),
    ]
    palette: List[int] = []
    for i in range(256):
        color = colors[i % len(colors)] if i < num_classes else (0, 0, 0)
        palette.extend(color)
    return palette


def predict_image(
    model: nn.Module,
    image_path: Path,
    out_path: Path,
    image_size: int,
    num_classes: int,
    device: torch.device,
) -> None:
    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    resized = image.resize((image_size, image_size), Image.BILINEAR)
    tensor = image_to_tensor(resized).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    mask = Image.fromarray(pred, mode="P")
    mask.putpalette(make_palette(num_classes))
    mask = mask.resize(original_size, Image.NEAREST)
    ensure_dir(out_path.parent)
    mask.save(out_path)


def inference(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_checkpoint_model(args, Path(args.checkpoint), device)
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    if input_path.is_dir():
        paths = [p for p in sorted(input_path.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        for path in tqdm(paths):
            predict_image(
                model,
                path,
                output_dir / f"{path.stem}_mask.png",
                args.image_size,
                args.num_classes,
                device,
            )
    else:
        predict_image(
            model,
            input_path,
            output_dir / f"{input_path.stem}_mask.png",
            args.image_size,
            args.num_classes,
            device,
        )


def smoke_test(args: argparse.Namespace) -> None:
    """无数据集时用于检查模型输出尺寸和损失计算。"""
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    args.base_dim = min(args.base_dim, 16)
    args.state_dim = min(args.state_dim, 8)
    args.depths = [1, 1, 1, 1]
    model = build_model(args).to(device)
    image_size = max(64, args.image_size if args.image_size <= 128 else 64)
    x = torch.randn(1, 3, image_size, image_size, device=device)
    y = torch.randint(0, args.num_classes, (1, image_size, image_size), device=device)
    criterion = DiceCELoss(args.num_classes)
    logits = model(x)
    loss = criterion(logits, y)
    print(f"input={tuple(x.shape)} output={tuple(logits.shape)} loss={loss.item():.4f}")


def parse_seeds(text: str) -> List[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DAVM-UNet 水稻病害分割程序")
    parser.add_argument("--mode", choices=["train", "test", "infer", "smoke"], default="smoke")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--split-csv", type=str, default="")
    parser.add_argument("--eval-split", type=str, default="test")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="runs/davm_unet")
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--base-dim", type=int, default=144)
    parser.add_argument("--depths", type=int, nargs=4, default=[2, 2, 2, 2])
    parser.add_argument("--state-dim", type=int, default=16)
    parser.add_argument("--drop-path-rate", type=float, default=0.0)
    parser.add_argument("--csff-dropout", type=float, default=0.0)

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--repeat-factor", type=int, default=10)
    parser.add_argument("--seeds", type=parse_seeds, default=[42])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "test":
        if not args.checkpoint:
            raise ValueError("test 模式需要 --checkpoint。")
        evaluate(args)
    elif args.mode == "infer":
        if not args.checkpoint or not args.input:
            raise ValueError("infer 模式需要 --checkpoint 与 --input。")
        inference(args)
    elif args.mode == "smoke":
        smoke_test(args)


if __name__ == "__main__":
    main()
