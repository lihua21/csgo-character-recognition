"""CSGO 人物识别系统 —— 模型定义与预处理配置（训练、评估、推理、Web 服务共用）

所有入口（train.py / evaluate.py / predict.py / app.py）都必须从这里导入模型结构与预处理，
避免训练用 192、推理用 224 之类的尺寸不一致问题。
"""
import torch
import torch.nn as nn
from torchvision import models, transforms

# 类别顺序与训练时 ImageFolder 的字母序保持一致：CT -> 0, T -> 1
CLASS_NAMES = ["CT", "T"]
CLASS_NAMES_ZH = {"CT": "反恐精英（CT）", "T": "恐怖分子（T）"}

DEFAULT_IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SUPPORTED_ARCHS = ("simple_cnn", "mobilenet_v2", "resnet18")


def _conv_bn_relu(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """E1 基线模型：4 个卷积块 + 全局平均池化 + 全连接，从零训练。"""

    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv_bn_relu(3, 32),
            _conv_bn_relu(32, 64),
            _conv_bn_relu(64, 128),
            _conv_bn_relu(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(arch="mobilenet_v2", num_classes=2, pretrained=True, dropout=0.3):
    """根据名称构建模型。arch 取值：simple_cnn / mobilenet_v2 / resnet18。"""
    if arch == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout)

    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model.last_channel, num_classes),
        )
        return model

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model.fc.in_features, num_classes),
        )
        return model

    raise ValueError(f"不支持的模型结构: {arch}，可选: {SUPPORTED_ARCHS}")


def set_trainable_layers(model, arch, freeze_backbone=False, unfreeze_ratio=1.0):
    """冻结/解冻主干参数。

    freeze_backbone=True 时只训练分类头；否则解冻末尾 unfreeze_ratio 比例的特征层。
    """
    if arch == "simple_cnn":
        return model

    if arch == "mobilenet_v2":
        backbone_params = list(model.features.parameters())
        head = model.classifier
    else:  # resnet18
        backbone = nn.Sequential(
            model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4
        )
        backbone_params = list(backbone.parameters())
        head = model.fc

    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) in head_ids:
            p.requires_grad = True
            continue
        if freeze_backbone:
            p.requires_grad = False

    if freeze_backbone:
        return model

    # 按层解冻末尾部分（按参数在 features 中的出现顺序近似按深度排列）
    keep = int(len(backbone_params) * unfreeze_ratio)
    cut = len(backbone_params) - keep
    for idx, p in enumerate(backbone_params):
        if idx < cut:
            p.requires_grad = False
    return model


def build_transforms(img_size=DEFAULT_IMG_SIZE, train=False, aug=True):
    """训练/验证/推理统一预处理。训练增强可选，验证与推理保持确定性。"""
    if train:
        steps = []
        if aug:
            steps += [
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(8),
                transforms.ColorJitter(0.2, 0.2, 0.15, 0.03),
            ]
        else:
            steps += [transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip(p=0.5)]
        steps += [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
        return transforms.Compose(steps)

    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def save_checkpoint(path, model, arch, class_names, img_size, best_val_acc, best_epoch, config):
    torch.save({
        "arch": arch,
        "class_names": list(class_names),
        "img_size": int(img_size),
        "model_state_dict": model.state_dict(),
        "best_val_acc": float(best_val_acc),
        "best_epoch": int(best_epoch),
        "config": config,
    }, path)


def load_model(checkpoint_path, device="cpu"):
    """加载 best_model.pth，返回 (eval 状态的模型, checkpoint 字典)。"""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "mobilenet_v2")
    class_names = ckpt.get("class_names", CLASS_NAMES)
    model = build_model(arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
