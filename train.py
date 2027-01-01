import argparse
import json
import time
import random
from pathlib import Path

# 必须在 import numpy/torch 之前执行：修正平台注入的 OMP_NUM_THREADS=0（libgomp 非法值），
# 否则每个 DataLoader worker 都会打印 libgomp 告警并回退为占满全部 CPU 核。
from utils.env import sanitize_thread_env

sanitize_thread_env(default_threads=1)

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import GroupShuffleSplit

from config import *
from datasets.vindr_dataset import build_image_index, load_annotations, VinDrMammoDataset
from models.resnet50_custom import build_model as build_custom
from models.resnet50_torchvision import build_model as build_torchvision
from utils.metrics import calculate_metrics, select_threshold
from utils.visualization import save_curves, save_evaluation
from utils.timing import TrainingTimer, format_seconds, run_epoch_timed


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_splits(df, validation_ratio, seed):
    """官方 test 保持不动；仅从官方 training 按 study_id 切分 train/val。"""
    official_train = df[df["split"].astype(str).str.lower() == "training"].copy()
    official_test = df[df["split"].astype(str).str.lower() == "test"].copy()
    if official_train.empty or official_test.empty:
        raise ValueError("未找到官方 training/test 划分，请检查 CSV 的 split 列。")
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_ratio,
                                 random_state=seed)
    train_idx, val_idx = next(splitter.split(
        official_train, official_train["label"], groups=official_train["study_id"]))
    train_df = official_train.iloc[train_idx].copy()
    val_df = official_train.iloc[val_idx].copy()

    # 双重检查：同一 study 绝不能跨 train/val/test
    groups = [set(x["study_id"]) for x in (train_df, val_df, official_test)]
    if (groups[0] & groups[1]) or (groups[0] & groups[2]) or (groups[1] & groups[2]):
        raise RuntimeError("检测到 study_id 跨集合，已停止训练以避免数据泄漏。")
    return train_df, val_df, official_test


def build_train_sampler(df, power):
    """逆频加权过采样采样器：power 越大恶性样本被抽到的概率越高。"""
    counts = df["label"].value_counts().reindex([0, 1], fill_value=0).to_numpy(float)
    if np.any(counts == 0):
        raise RuntimeError("训练集中缺少某一类别，无法构建过采样权重。")
    class_w = (counts.sum() / (2.0 * counts)) ** power
    label_to_w = {0: float(class_w[0]), 1: float(class_w[1])}
    # pandas 在 copy-on-write 模式下会返回只读数组，PyTorch 转 tensor 时会告警，
    # 这里显式 copy 一份可写数组再构造张量
    sample_w = np.array(
        df["label"].astype(int).map(label_to_w).to_numpy(np.float64), copy=True)
    print(f"[过采样] WeightedRandomSampler power={power:g}，"
          f"类别权重 benign={class_w[0]:.4f}, malignant={class_w[1]:.4f}")
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_w),
        num_samples=len(df),
        replacement=True,
    )


def _init_worker(_worker_id):
    """worker 进程内单线程运行，避免 OpenMP/BLAS 线程与多进程预取互相争抢 CPU。"""
    torch.set_num_threads(1)


def make_loader(df, image_index, shuffle, cache_dir=None, drop_last=False,
                augment=False, persistent_workers=None, prefetch_factor=None,
                sampler=None):
    dataset = VinDrMammoDataset(df, image_index, IMAGE_SIZE, cache_dir=cache_dir,
                                augment=augment)
    if persistent_workers is None:
        persistent_workers = PERSISTENT_WORKERS
    if prefetch_factor is None:
        prefetch_factor = PREFETCH_FACTOR
    loader_kwargs = {}
    if NUM_WORKERS > 0:
        # 常驻 worker 避免每个 epoch 重新 fork；prefetch 让 CPU 提前准备下一批
        loader_kwargs["persistent_workers"] = bool(persistent_workers)
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    if sampler is not None:
        # 使用自定义采样器时不能同时开启 shuffle
        shuffle = False
    if NUM_WORKERS > 0:
        loader_kwargs["worker_init_fn"] = _init_worker
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        **loader_kwargs,
    )


def run_epoch(model, loader, criterion, optimizer, device, scaler=None, train=False):
    model.train(train)
    total_loss, count = 0.0, 0
    all_labels, all_probs = [], []
    for images, labels, _ in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with torch.amp.autocast(
                device_type=device.type,
                enabled=(scaler is not None and device.type == "cuda"),
            ):
                logits = model(images)
                loss = criterion(logits, labels)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        probs = torch.softmax(logits.detach(), dim=1)[:, 1]
        total_loss += loss.item() * labels.size(0)
        count += labels.size(0)
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
    return total_loss / max(count, 1), np.asarray(all_labels), np.asarray(all_probs)


def main():
    global BATCH_SIZE, IMAGE_SIZE, NUM_WORKERS
    parser = argparse.ArgumentParser(description="VinDr-Mammo ResNet50 binary classification")
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT))
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="离线预处理缓存目录（prepare_cache.py 生成）；默认 CACHE_ROOT/img<image_size>，"
             "传入 none 强制直接读取 DICOM",
    )

    parser.add_argument("--output", type=str, default=str(OUTPUT_ROOT))
    parser.add_argument(
        "--model",
        choices=[
            "ResNet50",
            "ResNeXt50",
            "ConvNeXt-Tiny",
            "DenseNet121",
            "EfficientNet-B0",
            "Swin-Tiny"
        ],
        default=MODEL,
        help="网络结构"
    )

    parser.add_argument(
        "--model-source",
        choices=["custom", "torchvision"],
        default=MODEL_SOURCE,
        help="模型来源：custom（自定义实现）或 torchvision（官方预训练模型）"
    )
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=PERSISTENT_WORKERS,
        help="保持 DataLoader worker 常驻，避免每个 epoch 重新 fork",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=PREFETCH_FACTOR,
        help="每个 worker 预取的批次数（仅 workers > 0 生效）",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--val-ratio", type=float, default=VALIDATION_RATIO)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=USE_PRETRAINED,
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=USE_AMP,
    )
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=AUGMENT,
        help="训练集是否启用在线数据增强",
    )
    parser.add_argument(
        "--sampler-power",
        type=float,
        default=SAMPLER_POWER,
        help="恶性类过采样强度：0 关闭（改用类别权重 CE），>0 启用 WeightedRandomSampler，"
             "1.0 为完全 1:1 平衡，0.5 为温和过采样",
    )
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=FREEZE_BACKBONE,
        help="冻结除 fc 分类头外的主干参数",
    )
    parser.add_argument(
        "--backbone-lr-ratio",
        type=float,
        default=BACKBONE_LR_RATIO,
        help="主干学习率相对 --lr 的倍率（分组学习率），1.0 表示与分类头相同",
    )
    parser.add_argument(
        "--exp-tag",
        type=str,
        default="",
        help="可选额外实验标签，拼在输出目录末尾",
    )
    args = parser.parse_args()

    BATCH_SIZE, IMAGE_SIZE, NUM_WORKERS = args.batch_size, args.image_size, args.workers
    set_seed(args.seed)
    data_root = Path(args.data_root)

    run_name = (
        f"img{args.image_size}"
        f"_bs{args.batch_size}"
        f"_wo{args.workers}"
        f"_pw{int(args.persistent_workers)}"
        f"_pf{args.prefetch_factor}"
        f"_ep{args.epochs}"
        f"_lr{args.lr:g}"
        f"_wd{args.weight_decay:g}"
        f"_val{args.val_ratio:g}"
        f"_seed{args.seed}"
        f"_pre{int(args.pretrained)}"
        f"_amp{int(args.amp)}"
        f"_pat{args.patience}"
        f"_aug{int(args.augment)}"
        f"_smp{args.sampler_power:g}"
        f"_frz{int(args.freeze_backbone)}"
        f"_blr{args.backbone_lr_ratio:g}"
    )
    if args.exp_tag:
        run_name = f"{run_name}_{args.exp_tag}"

    output_dir = Path(args.output) / args.model / args.model_source / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    args_dict = vars(args).copy()
    args_dict["output_dir"] = str(output_dir)
    with open(output_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(args_dict, f, ensure_ascii=False, indent=2)

    print("========== VinDr-Mammo 数据检查 ==========")
    # 先解析离线缓存：默认使用 CACHE_ROOT/img<size>；找不到时回退直读 DICOM 并给出提示
    explicit_cache = args.cache_dir is not None and args.cache_dir.lower() not in {
        "none", "off", "false"}
    if args.cache_dir is not None and args.cache_dir.lower() in {"none", "off", "false"}:
        cache_dir = None
    else:
        cache_dir = (Path(args.cache_dir) if args.cache_dir
                     else CACHE_ROOT / f"img{args.image_size}")
        if not (cache_dir / "manifest.csv").exists():
            message = (
                f"未找到离线缓存 {cache_dir}。建议先运行："
                f"python prepare_cache.py --image-size {args.image_size} --workers <CPU核数>"
            )
            if explicit_cache:
                raise FileNotFoundError(message)
            print(f"[缓存] {message}；本次将回退为直接读取 DICOM（CPU 可能成为瓶颈）。")
            cache_dir = None
    print("[缓存] 数据源：",
          f"离线 PNG 缓存 {cache_dir}" if cache_dir else "原始 DICOM（较慢）")
    args_dict["cache_dir"] = str(cache_dir) if cache_dir else None
    with open(output_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(args_dict, f, ensure_ascii=False, indent=2)

    if cache_dir is not None:
        # 仅使用离线缓存：直接从 manifest.csv 读取标签与划分，跳过原始 CSV/DICOM 校验
        manifest_path = cache_dir / "manifest.csv"
        df = pd.read_csv(manifest_path, dtype={"image_id": str})
        required = {"study_id", "image_id", "label", "split", "cache_file"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(f"缓存 manifest 缺少必要列：{sorted(missing_cols)}")
        df["label"] = df["label"].astype(int)
        image_index = {}
        print("[缓存] 使用 manifest.csv 作为标签来源，已跳过原始 DICOM 目录校验")
    else:
        df = load_annotations(data_root)
        image_index = build_image_index(data_root / "images")
        print("实际扫描到的 DICOM 数量：", len(image_index))
        matched = df["image_id"].astype(str).isin(image_index)
        print(f"CSV 匹配率：{matched.sum()}/{len(df)} ({matched.mean():.2%})")
        if len(image_index) < 1000 or matched.mean() < 0.95:
            raise RuntimeError(
                "当前影像数量或 CSV 匹配率不足，拒绝启动正式训练。"
                "请确认 AutoDL 上使用的是完整 images/ 目录，而不是样例影像目录。"
            )
        # 不允许静默丢弃缺失文件；完整数据必须逐条匹配
        if not matched.all():
            raise RuntimeError(f"有 {int((~matched).sum())} 条 CSV 影像缺少 DICOM 文件。")

    print("标签分布：", df["label"].value_counts().sort_index().to_dict())
    print("study 数量：", df["study_id"].nunique())
    print("CSV 影像记录：", len(df))

    train_df, val_df, test_df = make_splits(df, args.val_ratio, args.seed)
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"{name}: rows={len(part)}, studies={part.study_id.nunique()}, "
              f"labels={part.label.value_counts().sort_index().to_dict()}")

    loader_extra = {
        "persistent_workers": args.persistent_workers,
        "prefetch_factor": args.prefetch_factor,
    }
    if args.sampler_power < 0:
        raise ValueError("--sampler-power 不能为负数。")
    train_sampler = (build_train_sampler(train_df, args.sampler_power)
                     if args.sampler_power > 0 else None)
    train_loader = make_loader(train_df, image_index, True, cache_dir,
                               drop_last=True, augment=args.augment,
                               sampler=train_sampler, **loader_extra)
    val_loader = make_loader(val_df, image_index, False, cache_dir, **loader_extra)
    test_loader = make_loader(test_df, image_index, False, cache_dir, **loader_extra)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print("运行设备：", device)
    if args.model == "custom":
        model = build_custom(num_classes=2, pretrained=args.pretrained)
    else:
        model = build_torchvision(num_classes=2, pretrained=args.pretrained)
    model.to(device)

    # 类别不平衡处理二选一：采样器已做过采样时不再叠加类别权重，避免双重补偿
    counts = train_df["label"].value_counts().reindex([0, 1], fill_value=0).values
    if np.any(counts == 0):
        raise RuntimeError("训练集中缺少某一类别，无法进行有效二分类训练。")
    if train_sampler is not None:
        criterion = nn.CrossEntropyLoss()
        print("[过采样] 已启用 WeightedRandomSampler，CrossEntropyLoss 使用无类别权重")
    else:
        class_weights = len(train_df) / (2.0 * counts)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
        print(f"[优化] 未启用过采样，CrossEntropyLoss 使用类别权重：{class_weights}")
    if args.freeze_backbone:
        frozen = 0
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False
                frozen += 1
        print(f"[优化] 已冻结主干参数：{frozen} 个参数张量，仅训练 fc 分类头")

    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("fc."):
            head_params.append(param)
        else:
            backbone_params.append(param)
    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": args.lr})
    if backbone_params:
        param_groups.append({
            "params": backbone_params,
            "lr": args.lr * args.backbone_lr_ratio,
        })
    print(
        f"[优化] 分组学习率：head={args.lr:g}，"
        f"backbone={args.lr * args.backbone_lr_ratio:g} "
        f"(ratio={args.backbone_lr_ratio:g})"
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=(args.amp and device.type == "cuda"),
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
        "val_pr_auc": [],
        "data_time": [],
        "compute_time": [],
        "epoch_time": [],
    }
    best_auc, patience_count = -1.0, 0
    best_path = output_dir / "best_model.pth"

    timer = TrainingTimer(total_epochs=args.epochs)
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, _, _, tr_t = run_epoch_timed(
            model, train_loader, criterion, optimizer, device, scaler,
            train=True, epoch=epoch, timer=timer,
        )
        val_loss, y_val, p_val, val_t = run_epoch_timed(
            model, val_loader, criterion, None, device, None,
            train=False, epoch=epoch, timer=timer,
        )

        val_threshold = select_threshold(y_val, p_val)
        val_metrics = calculate_metrics(y_val, p_val, threshold=val_threshold)
        scheduler.step(val_loss)

        epoch_elapsed = time.perf_counter() - epoch_start
        stats = timer.update(
            epoch=epoch,
            data_time=tr_t["data_time"],
            compute_time=tr_t["compute_time"],
            epoch_elapsed=epoch_elapsed,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(float(val_metrics["auc"]))
        history["val_pr_auc"].append(float(val_metrics["pr_auc"]))
        history["data_time"].append(stats["epoch_data_time"])
        history["compute_time"].append(stats["epoch_compute_time"])
        history["epoch_time"].append(stats["epoch_elapsed"])

        print(
            f"Epoch(val) [{epoch}][{len(val_loader)}]\t"
            f"train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}, "
            f"val_auc: {val_metrics['auc']:.4f}, "
            f"val_pr_auc: {val_metrics['pr_auc']:.4f}, "
            f"val_threshold: {val_threshold:.4f}, "
            f"val_sensitivity: {val_metrics['sensitivity']:.4f}"
        )

        score = val_metrics["auc"]
        if np.isfinite(score) and score > best_auc:
            best_auc, patience_count = score, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_val_auc": best_auc,
                    "best_val_pr_auc": float(val_metrics["pr_auc"]),
                    "threshold": float(val_threshold),
                    "MODEL_SOURCE": args.model,
                },
                best_path,
            )
        else:
            patience_count += 1
        if patience_count >= args.patience:
            print("验证集指标连续未提升，提前停止。")
            stopped_early = True
            break

    summary = timer.save_summary(output_dir, stopped_early=stopped_early)
    print(
        f"训练结束 | CPU/Data={format_seconds(summary['cpu_data_elapsed_sec'])} | "
        f"GPU={format_seconds(summary['gpu_compute_elapsed_sec'])} | "
        f"Total={format_seconds(summary['total_elapsed_sec'])}"
    )

    if not best_path.exists():
        raise RuntimeError("未能保存有效模型，请检查训练数据和标签。")
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    threshold = float(checkpoint.get("threshold", 0.5))

    test_loss, y_test, p_test = run_epoch(model, test_loader, criterion, None,
                                          device, None, train=False)
    test_metrics = calculate_metrics(y_test, p_test, threshold=threshold)
    test_metrics["test_loss"] = test_loss
    test_metrics["best_epoch"] = int(checkpoint["epoch"])
    test_metrics["threshold"] = threshold
    if "best_val_pr_auc" in checkpoint:
        test_metrics["best_val_pr_auc"] = float(checkpoint["best_val_pr_auc"])
    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame({"label": y_test, "malignant_probability": p_test}).to_csv(
        output_dir / "test_predictions.csv", index=False)
    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_curves(history, output_dir)
    save_evaluation(y_test, p_test, output_dir, threshold=threshold)
    print("测试集结果：", json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print("实验输出目录：", output_dir.resolve())


if __name__ == "__main__":
    main()
