from pathlib import Path

# 修改为 AutoDL 上解压后的数据集根目录：
# 该目录下应直接包含 metadata.csv、breast-level_annotations.csv、images/ 等。
DATA_ROOT = Path("/root/autodl-tmp/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0")

OUTPUT_ROOT = Path("/root/autodl-tmp/VinDr_Mammo_ResNet50/outputs")

# 离线预处理缓存根目录（由 prepare_cache.py 生成，实际使用 CACHE_ROOT/img<IMAGE_SIZE>）
# 原始 DICOM 约 338GB；缓存约 2-4GB，训练读取快约 100 倍，且便于跨实例迁移。
CACHE_ROOT = Path("/root/autodl-tmp/vindr_cache")

MODEL = "ResNet50"  # ResNet50（基础基线）, ResNeXt50（重点对照）, ConvNeXt-Tiny（重点对照）, DenseNet121（特征复用对照）, EfficientNet-B0（轻量化对照）, Swin-Tiny（Transformer 对照）
MODEL_SOURCE = "torchvision"  # custom 或 torchvision
IMAGE_SIZE = 512
BATCH_SIZE = 64
# DataLoader 进程数：建议设为可用 CPU 核数（不要超过实际核数，见 nproc / cgroup 配额）
NUM_WORKERS = 12
# 缓存后单样本读取很轻，保持 worker 常驻并预取，避免每个 epoch 重启进程与 GPU 空等
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 2
EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
VALIDATION_RATIO = 0.10
RANDOM_SEED = 42
USE_PRETRAINED = True
USE_AMP = True
EARLY_STOPPING_PATIENCE = 8
# 训练集在线数据增强（仅 train loader 生效）
AUGMENT = True
# 少数类（恶性）过采样强度：0 关闭（保留类别权重 CE）；>0 使用 WeightedRandomSampler
# 权重按 (总样本数 / (2 * 类样本数)) ** power 计算：1.0 完全 1:1 平衡，0.5 为温和过采样
SAMPLER_POWER = 0.5
# 冻结主干，仅训练分类头；以及主干相对分类头的学习率倍率（分组学习率）
FREEZE_BACKBONE = False
BACKBONE_LR_RATIO = 0.1

# 二分类标签定义
BENIGN_BIRADS = {"BI-RADS 1", "BI-RADS 2", "BI-RADS 3"}
MALIGNANT_BIRADS = {"BI-RADS 4", "BI-RADS 5"}
EXCLUDED_BIRADS = {"BI-RADS 0"}
