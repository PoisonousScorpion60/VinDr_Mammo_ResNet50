# VinDr-Mammo ResNet50 二分类实验

本项目针对 VinDr-Mammo 的乳腺级别 BI-RADS 标签进行单张 DICOM 影像二分类，提供自定义 ResNet50 与 torchvision ResNet50 两种实现。

## 本次 ResNet50 排查与调优记录

修复以下关键问题后，才得到当前保留的最优实验结果：

1. **模型来源参数没有生效。** 旧入口拿 `ResNet50` 网络名去判断是否等于 `custom`，使 `--model-source` 无法正确控制模型构建。现在按 `--model-source` 选择 torchvision 或 custom，并把来源写入 checkpoint。
2. **checkpoint 元数据覆盖了模型权重字段。** 保存结构名时误用了 `model` 键，训练结束回载时因此失败。现用独立的 `architecture` 字段记录结构，`model` 保持为完整 state dict；本次运行已成功回载并完成测试评价。
3. **从零初始化和类别不平衡拖累基线。** 对比后采用 torchvision ImageNet 预训练权重；训练集使用 0.5 强度温和过采样，并保持损失函数无类别权重，避免重复补偿。配合 512 输入、batch 64、`weight_decay=0.01`、在线增强和主干学习率倍率 0.1。
4. **实验选择必须隔离官方 test 集。** train/validation/test 按 `study_id` 分组且互不交叉；模型按 validation AUC 保存，test 仅用于最终评价。

本次固定划分、seed 42 的 best checkpoint 来自第 10 轮：验证 AUC **0.7898**、验证 PR-AUC **0.3267**。官方 test 结果为 AUC **0.7573**、PR-AUC **0.3286**、敏感度 **0.6465**、特异度 **0.7346**。当前结果目录保留模型权重、参数、训练历史、测试预测、指标图表，以及完整控制台日志 `console.log`。

## 1. 标签定义

- BI-RADS 1、2、3：0（良性）
- BI-RADS 4、5：1（恶性）
- BI-RADS 0 及其他无法映射的值：排除

这是本项目预先定义的实验标签映射，不代表病理确诊结果。BI-RADS 是影像学评估类别。

## 2. 数据目录

将完整数据集解压到 AutoDL，例如：

```text
/root/autodl-tmp/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0/
├── metadata.csv
├── breast-level_annotations.csv
├── finding_annotations.csv
├── images/
│   ├── <study 或其他子目录>/
│   │   ├── <image_id>.dicom
│   │   └── ...
└── LICENSE.txt
```

程序递归扫描 `images/`，通过 DICOM 文件名（去掉扩展名）与 `breast-level_annotations.csv` 的 `image_id` 匹配。不会假设固定的影像子文件夹名称。

## 3. 环境安装（AutoDL）

建议选择带 NVIDIA GPU 的 PyTorch 镜像。进入项目目录后：

```bash
conda create -n vindr_resnet python=3.10 -y
conda activate vindr_resnet
pip install -r requirements.txt
```

若 PyTorch/CUDA 与 AutoDL 镜像不匹配，请按 AutoDL 当前镜像对应的 PyTorch/CUDA 版本安装 torch 和 torchvision，再安装其余依赖。

## 4. 修改数据路径

打开 `config.py`，将 `DATA_ROOT` 改为完整数据集根目录。也可以在启动时通过 `--data-root` 指定。

## 5. 启动训练

自定义 ResNet50：

```bash
python train.py --model ResNet50 --model-source custom --epochs 30 --batch-size 8 --image-size 512 --workers 4 --no-pretrained
```

torchvision ResNet50：

```bash
python train.py --model ResNet50 --model-source torchvision --epochs 30 --batch-size 64 --image-size 512 --workers 12 --pretrained --weight-decay 0.01 --sampler-power 0.5 --backbone-lr-ratio 0.1
```

当前 `config.py` 默认使用验证集表现最好的 torchvision 配置。显存不足时可将 batch size 调低，例如 `--batch-size 32`。自定义版本不支持自动加载预训练权重。

本次保留的固定划分实验按验证 AUC 选择 checkpoint；实际指标和本次排查修复记录见本文开头。完整控制台输出保存在本目录的 `console.log`。

## 6. 数据划分与防泄漏

程序保留 CSV 官方 `test` 集；只在官方 `training` 集中使用 `GroupShuffleSplit`，以 `study_id` 为分组划分训练集和验证集。程序会检查三者 study_id 是否交叉。这样可避免同一检查中的影像进入不同集合。

注意：官方划分字段为 `training` 和 `test`，不是 `train` 和 `validation`。验证集由官方 training 部分内部划分得到。

## 7. 影像预处理

- 使用 pydicom 读取 DICOM 像素。
- 根据 RescaleSlope/RescaleIntercept 做线性变换。
- 对 MONOCHROME1 进行灰度反转。
- 使用 0.5% 和 99.5% 分位数进行强度截断与归一化。
- Resize 到指定正方形尺寸，默认 512×512。
- 单通道灰度复制为 3 通道，并按 ImageNet 均值方差标准化。

本项目是基础基线实现；正式研究可进一步比较保留长宽比、胸壁方向处理、乳房区域裁剪、CLAHE、不同输入分辨率等预处理策略。

## 8. 类别不平衡

原始数据中 BI-RADS 4/5（恶性组）仅占约 5%，项目提供两种互斥的过采样补偿方式（只作用于训练集，val/test 保持原始分布）：

默认使用逆频加权采样器 `WeightedRandomSampler`，`--sampler-power` 控制强度：

- `--sampler-power 0`：关闭采样器，CrossEntropyLoss 使用逆频类别权重（旧基线行为）
- `--sampler-power 0.5`（默认）：温和过采样，恶性占比提升到约 18%
- `--sampler-power 1.0`：完全 1:1 平衡，样本少时容易过拟合

启用采样器时 CrossEntropyLoss 自动改为无类别权重，避免双重补偿。**不要**复制或原地修改原始 DICOM 做离线过采样，否则会破坏按 `study_id` 的防泄漏划分。报告结果时不要只看 Accuracy，应同时关注 Sensitivity、Specificity、F1、ROC-AUC 和 **PR-AUC**（正类稀少时比 ROC-AUC 更能反映少数类表现）。

## 9. 输出文件

每种模型分别保存在 `outputs/<model>/`：

- `best_model.pth`：验证集 AUC 最优权重
- `test_metrics.json`：测试集评价指标（含 `auc`、`pr_auc`）
- `test_predictions.csv`：测试集标签与恶性概率
- `history.json`：训练/验证损失、验证集 AUC / PR-AUC 记录
- `loss_curve.png`
- `confusion_matrix.png`
- `roc_curve.png`
- `pr_curve.png`

## 10. 重要限制与注意事项

1. 上传的样例 ZIP 只包含一个目录下的 4 张 DICOM，不足以正式训练。程序扫描影像数少于 1000 或匹配率低于 95% 时会主动停止；并且要求有效标注记录全部匹配。
2. 当前实现按单张影像进行分类，同一乳房的 CC/MLO 视图分别作为样本，不是四视图融合模型。
3. BI-RADS 4/5 被合并为“恶性风险组”是实验操作定义，不能表述为所有样本均经病理证实恶性。
4. 数据集使用前应遵守原始数据集许可协议及访问条件。
5. 医学影像模型的结果仅用于科研实验，不用于临床诊断或治疗决策。
6. 两个模型的随机初始化不同；比较时应固定随机种子，并建议多次重复实验报告均值和标准差。
7. 当前版本不包含外部独立验证集，也没有实现患者级临床决策或多视图融合。

## 11. 复现实验建议

先用完整数据进行小规模 smoke test（例如 1 个 epoch、较小 batch size），确认 DICOM 解码、路径匹配、GPU、保存和评价流程无误；再启动正式训练。自定义网络与 torchvision 网络应保持相同的数据划分、图像尺寸、训练轮数、优化器和评价标准。
