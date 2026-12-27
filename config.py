from pathlib import Path

# 修改为 AutoDL 上解压后的数据集根目录：
# 该目录下应直接包含 metadata.csv、breast-level_annotations.csv、images/ 等。
DATA_ROOT = Path("/root/autodl-tmp/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0")

OUTPUT_ROOT = Path("/root/autodl-tmp/VinDr_Mammo_ResNet50/outputs")
MODEL_NAME = "custom"  # custom 或 torchvision
IMAGE_SIZE = 512
BATCH_SIZE = 8
NUM_WORKERS = 4
EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
VALIDATION_RATIO = 0.10
RANDOM_SEED = 42
USE_PRETRAINED = False
USE_AMP = True
EARLY_STOPPING_PATIENCE = 8

# 二分类标签定义
BENIGN_BIRADS = {"BI-RADS 1", "BI-RADS 2", "BI-RADS 3"}
MALIGNANT_BIRADS = {"BI-RADS 4", "BI-RADS 5"}
EXCLUDED_BIRADS = {"BI-RADS 0"}
