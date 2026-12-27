import os
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

from config import BENIGN_BIRADS, MALIGNANT_BIRADS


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
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = np.max(arr) - arr

    # 排除极端像素值影响，将有效动态范围映射到 0-255
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError(f"DICOM 不包含有效像素：{path}")
    low, high = np.percentile(arr[finite], [0.5, 99.5])
    if high <= low:
        low, high = float(np.min(arr[finite])), float(np.max(arr[finite]))
    if high <= low:
        arr = np.zeros_like(arr, dtype=np.uint8)
    else:
        arr = np.clip((arr - low) / (high - low), 0, 1)
        arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


class VinDrMammoDataset(Dataset):
    def __init__(self, dataframe, image_index, image_size=512):
        self.df = dataframe.reset_index(drop=True)
        self.image_index = image_index
        self.image_size = int(image_size)
        missing = [x for x in self.df["image_id"].astype(str) if x not in image_index]
        if missing:
            sample = missing[:10]
            raise FileNotFoundError(
                f"CSV 中有 {len(missing)} 条影像无法在 images/ 中匹配。"
                f"示例 image_id：{sample}。请确认使用完整 images 文件夹。"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_id = str(row["image_id"])
        image = read_dicom(self.image_index[image_id])
        # 统一尺寸后转为 3 通道，以兼容 ResNet50 的标准输入层
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.repeat(array[None, :, :], 3, axis=0)
        # 使用 ImageNet 均值/方差进行标准化；灰度图复制为三通道
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        array = (array - mean) / std
        x = torch.from_numpy(array.copy()).float()
        y = torch.tensor(int(row["label"]), dtype=torch.long)
        return x, y, image_id
