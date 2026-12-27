"""使用 torchvision.models.resnet50 的标准 API 实现。"""
from torchvision.models import resnet50, ResNet50_Weights


def build_model(num_classes=2, pretrained=False):
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = __import__("torch").nn.Linear(in_features, num_classes)
    return model
