import os
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

from config import BENIGN_BIRADS, MALIGNANT_BIRADS

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def build_image_index(images_dir):
    """递归扫描影像目录，以 DICOM 文件名（不含扩展名）建立 image_id 索引。"""
    images_dir = Path(images_dir)
    if not images_dir.exists():
        raise FileNotFoundError(f"影像目录不存在：{images_dir}")
    index = {}
    supported = {".dicom", ".dcm"}
    for path in images_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in supported:
            image_id = path.stem
            if image_id in index:
                raise RuntimeError(f"发现重复 image_id：{image_id}\n{index[image_id]}\n{path}")
            index[image_id] = path
    return index


def map_birads(value):
    """BI-RADS 1-3 -> 0（良性）；BI-RADS 4-5 -> 1（恶性）；其他返回 None。"""
    value = str(value).strip()
    if value in BENIGN_BIRADS:
        return 0
    if value in MALIGNANT_BIRADS:
        return 1
    return None


def load_annotations(data_root):
    csv_path = Path(data_root) / "breast-level_annotations.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"缺少标注文件：{csv_path}")
    df = pd.read_csv(csv_path)
    required = {"study_id", "image_id", "breast_birads", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要列：{sorted(missing)}")
    df["label"] = df["breast_birads"].apply(map_birads)
    before = len(df)
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    print(f"[数据标签] CSV 总记录：{before}；排除非 1-5 级记录：{before-len(df)}")
    return df


def read_dicom(path):
    """读取 DICOM 灰度像素，处理 MONOCHROME1、RescaleSlope/Intercept 和百分位归一化。"""
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError("缺少 pydicom，请先安装 requirements.txt 中的依赖。") from exc

    ds = pydicom.dcmread(str(path))
    raw = ds.pixel_array
    arr = raw.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    if slope != 1.0:
        arr *= slope
    if intercept != 0.0:
        arr += intercept

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        np.subtract(np.float32(arr.max()), arr, out=arr)

    # 排除极端像素值影响，将有效动态范围映射到 0-255
    finite_mask = None
    if raw.dtype.kind not in "ui" or not (np.isfinite(slope) and np.isfinite(intercept)):
        finite_mask = np.isfinite(arr)
        if not finite_mask.any():
            raise ValueError(f"DICOM 不包含有效像素：{path}")

    # 百万级像素做规则抽样统计百分位即可，避免全量排序带来的 CPU 开销
    if finite_mask is not None:
        values = arr[finite_mask]
        if values.size > 2_000_000:
            values = values[:: max(1, values.size // 2_000_000)]
    else:
        step = max(1, int(np.sqrt(arr.size / 2_000_000)))
        values = arr[::step, ::step].ravel()

    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        arr = np.zeros(arr.shape, dtype=np.uint8)
    else:
        np.subtract(arr, low, out=arr)
        arr /= (high - low)
        np.clip(arr, 0, 1, out=arr)
        arr *= 255.0
        arr = arr.astype(np.uint8)
    return Image.fromarray(arr, mode="L")


class VinDrMammoDataset(Dataset):
    """支持两种数据源：离线 PNG 缓存（推荐）或直接读取原始 DICOM。"""

    def __init__(self, dataframe, image_index=None, image_size=512, cache_dir=None,
                 augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.image_index = image_index or {}
        self.image_size = int(image_size)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.augment = bool(augment)
        self.image_ids = self.df["image_id"].astype(str).tolist()
        self.labels = self.df["label"].astype(int).tolist()

        if self.cache_dir is not None:
            self.paths = self._resolve_cache_paths(self.image_ids)
        else:
            missing = [x for x in self.image_ids if x not in self.image_index]
            if missing:
                sample = missing[:10]
                raise FileNotFoundError(
                    f"CSV 中有 {len(missing)} 条影像无法在 images/ 中匹配。"
                    f"示例 image_id：{sample}。请确认使用完整 images 文件夹。"
                )
            self.paths = [self.image_index[x] for x in self.image_ids]
        self.using_cache = self.cache_dir is not None

    def _resolve_cache_paths(self, image_ids):
        """优先按 manifest.csv 定位缓存文件，缺失时回退到默认命名规则。"""
        path_map = {}
        manifest_path = self.cache_dir / "manifest.csv"
        if manifest_path.exists():
            manifest = pd.read_csv(manifest_path, dtype={"image_id": str})
            for image_id, rel in zip(manifest["image_id"], manifest["cache_file"]):
                path_map[str(image_id)] = self.cache_dir / str(rel)
        paths, missing = [], []
        for image_id in image_ids:
            path = path_map.get(image_id)
            if path is None:
                candidate = self.cache_dir / "images" / f"{image_id}.png"
                if candidate.exists():
                    path = candidate
            if path is None or not path.exists():
                missing.append(image_id)
            else:
                paths.append(path)
        if missing:
            raise FileNotFoundError(
                f"离线缓存 {self.cache_dir} 缺少 {len(missing)} 张影像，"
                f"示例：{missing[:10]}。请重新运行 prepare_cache.py，"
                "或使用 --cache-dir none 回退到直接读取 DICOM。"
            )
        return paths

    def _augment_image(self, image):
        """训练集在线数据增强：水平翻转、小角度旋转、随机缩放裁剪、亮度对比度扰动。"""
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            angle = random.uniform(-10.0, 10.0)
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR,
                                 fillcolor=0)
        if random.random() < 0.5:
            scale = random.uniform(0.85, 1.0)
            crop_size = max(1, int(round(self.image_size * scale)))
            left = random.randint(0, self.image_size - crop_size)
            top = random.randint(0, self.image_size - crop_size)
            image = image.crop((left, top, left + crop_size, top + crop_size))
            image = image.resize((self.image_size, self.image_size),
                                 Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        if random.random() < 0.5:
            contrast = random.uniform(0.9, 1.1)
            brightness = random.uniform(-0.05, 0.05)
            array = np.clip(array * contrast + brightness, 0.0, 1.0)
        return array

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        label = self.labels[index]
        path = self.paths[index]
        if self.using_cache:
            # 缓存已是目标尺寸的灰度 PNG，直接解码即可
            with Image.open(path) as image:
                if image.mode != "L":
                    image = image.convert("L")
                if image.size != (self.image_size, self.image_size):
                    image = image.resize((self.image_size, self.image_size),
                                         Image.Resampling.LANCZOS)
                if self.augment:
                    array = self._augment_image(image)
                else:
                    array = np.asarray(image, dtype=np.float32) / 255.0
        else:
            image = read_dicom(path)
            # 统一尺寸后转为 3 通道，以兼容 ResNet50 的标准输入层
            image = image.resize((self.image_size, self.image_size),
                                 Image.Resampling.LANCZOS)
            if self.augment:
                array = self._augment_image(image)
            else:
                array = np.asarray(image, dtype=np.float32) / 255.0

        array = np.repeat(array[None, :, :], 3, axis=0)
        # 使用 ImageNet 均值/方差进行标准化；灰度图复制为三通道
        array = (array - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
        y = torch.tensor(label, dtype=torch.long)
        return x, y, image_id
