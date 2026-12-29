"""离线预处理 VinDr-Mammo DICOM，生成可直接训练的紧凑缓存。

为什么需要：
- 原始 DICOM 约 338GB（单张约 20MB，3500x2800 16 位），每个 epoch 都要重复
  读取、归一化、缩放，DataLoader 的 CPU 耗时远大于 GPU 前向/反向，导致 GPU 空等。
- 预处理后每张图是 512x512 灰度 PNG（约 0.1-0.3MB），总体积约 2-4GB，
  读取速度提升约两个数量级，数据体积缩小约 100 倍，便于跨实例迁移。

用法：
    # 默认使用 config.py 的 DATA_ROOT，输出到 CACHE_ROOT/img<size>
    python prepare_cache.py --image-size 512 --workers 8

    # 指定目录 / 只做 smoke test
    python prepare_cache.py --cache-dir /root/autodl-tmp/vindr_cache/img512 --limit 32

    # 中断后直接重跑即可续传（已存在的 PNG 会跳过）
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

# 必须在 import numpy/ pandas 之前执行，避免子进程继承 OMP_NUM_THREADS=0 导致 libgomp 告警
from utils.env import sanitize_thread_env

sanitize_thread_env(default_threads=1)

import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import CACHE_ROOT, DATA_ROOT
from datasets.vindr_dataset import build_image_index, load_annotations, read_dicom


def available_cpu_count() -> int:
    """返回当前容器实际可用的 CPU 数（同时考虑 cgroup CPU 配额）。"""
    cpu_count = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpu_count = min(cpu_count, max(1, int(float(quota) / float(period))))
    except (OSError, ValueError):
        pass
    return max(1, cpu_count)


def process_one(task):
    """处理单张影像：读取 DICOM -> 百分位归一化 -> resize -> 保存 PNG。"""
    image_id, src, dst, image_size = task
    dst_path = Path(dst)
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return image_id, "skip"
    try:
        image = read_dicom(src)
        if image.size != (image_size, image_size):
            image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
        tmp_path = dst_path.with_suffix(".tmp")
        image.save(tmp_path, format="PNG", compress_level=3)
        os.replace(tmp_path, dst_path)
        return image_id, None
    except Exception as exc:  # 保留失败原因，便于重跑续传或排查
        return image_id, f"{type(exc).__name__}: {exc}"


def main():
    parser = argparse.ArgumentParser(description="预生成 VinDr-Mammo 训练缓存（PNG）")
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT))
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="输出缓存目录；默认 CACHE_ROOT/img<image-size>")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=available_cpu_count())
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 张，用于 smoke test")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    cache_dir = (Path(args.cache_dir) if args.cache_dir
                 else CACHE_ROOT / f"img{args.image_size}")
    images_dir = cache_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("image_size", -1)) != args.image_size:
            raise RuntimeError(
                f"缓存目录 {cache_dir} 已存在且 image_size={meta.get('image_size')}，"
                f"与当前 --image-size={args.image_size} 不一致，请更换 --cache-dir。"
            )

    print("========== 构建离线缓存 ==========")
    df = load_annotations(data_root)
    image_index = build_image_index(data_root / "images")
    missing = [x for x in df["image_id"].astype(str) if x not in image_index]
    if missing:
        raise FileNotFoundError(
            f"CSV 中有 {len(missing)} 条影像在 images/ 中找不到，示例：{missing[:5]}")

    if args.limit > 0:
        df = df.head(args.limit).copy()

    tasks = [
        (
            image_id,
            str(image_index[image_id]),
            str(images_dir / f"{image_id}.png"),
            args.image_size,
        )
        for image_id in df["image_id"].astype(str)
    ]

    processed = skipped = 0
    failures = {}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for image_id, error in tqdm(
            pool.map(process_one, tasks, chunksize=4),
            total=len(tasks), unit="img", desc="preprocess",
        ):
            if error is None:
                processed += 1
            elif error == "skip":
                skipped += 1
            else:
                failures[image_id] = error
    elapsed = time.perf_counter() - start

    manifest = df[["study_id", "image_id", "label", "split"]].copy()
    manifest["cache_file"] = manifest["image_id"].astype(str).map(
        lambda image_id: f"images/{image_id}.png")
    exists_mask = manifest["cache_file"].map(lambda rel: (cache_dir / rel).exists())
    missing_after = manifest.loc[~exists_mask, "image_id"].tolist()
    manifest = manifest[exists_mask].reset_index(drop=True)
    manifest.to_csv(cache_dir / "manifest.csv", index=False)

    if failures:
        failed_df = pd.DataFrame(
            [{"image_id": k, "error": v} for k, v in failures.items()])
        failed_df.to_csv(cache_dir / "failed.csv", index=False)

    total_bytes = sum(
        (cache_dir / rel).stat().st_size for rel in manifest["cache_file"])

    meta = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_data_root": str(data_root),
        "image_size": args.image_size,
        "format": "PNG grayscale uint8",
        "num_target": len(tasks),
        "num_cached": int(len(manifest)),
        "newly_processed": processed,
        "skipped_existing": skipped,
        "failed": len(failures),
        "elapsed_sec": round(elapsed, 2),
        "cache_size_gb": round(total_bytes / (1024 ** 3), 3),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    print(f"缓存目录：{cache_dir}")
    print(
        f"完成：新增 {processed}，跳过 {skipped}，失败 {len(failures)}；"
        f"可用 {len(manifest)}/{len(tasks)} 张；"
        f"体积 {meta['cache_size_gb']:.2f} GB；耗时 {elapsed:.1f}s"
    )
    if failures:
        sample = list(failures.items())[:5]
        raise RuntimeError(
            f"有 {len(failures)} 张影像处理失败（详见 failed.csv），示例：{sample}。"
            "修复后可直接重跑本脚本续传。")
    if missing_after:
        raise RuntimeError(
            f"manifest 中有 {len(missing_after)} 张缓存缺失，示例：{missing_after[:5]}。"
            "请重跑本脚本。")

    print("训练时会自动使用该缓存；跨实例迁移可直接打包复制该目录：")
    print(f"  tar -cf {cache_dir.name}.tar -C {cache_dir.parent} {cache_dir.name}")


if __name__ == "__main__":
    main()
