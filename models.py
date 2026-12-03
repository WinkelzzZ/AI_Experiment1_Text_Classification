"""CIFAR-10 图像分类模型定义。"""
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """基线模型：3 个卷积块（每块两层 3x3 卷积 + BN + ReLU）+ 全局平均池化。

    首个卷积使用 stride 2 降采样，控制 CPU 计算量。
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            self._block(32, 32),
            nn.MaxPool2d(2),
            self._block(32, 64),
            nn.MaxPool2d(2),
            self._block(64, 128),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力。"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(x).view(x.size(0), -1, 1, 1)
        return x * scale


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride=1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout) if use_se else nn.Identity()
        self.shortcut = nn.Sequential()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return torch.relu(out + self.shortcut(x))


class CIFARResNet(nn.Module):
    """适配 32x32 输入的 ResNet，stage 数、宽度、主干步长、SE 注意力均可配置。"""

    def __init__(self, num_classes=10, width=64, layers=(2, 2, 2, 2),
                 use_se=False, stem_stride=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, stem_stride, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        sizes = [width * 2 ** i for i in range(len(layers))]
        blocks = []
        cin = width
        for i, (cout, n) in enumerate(zip(sizes, layers)):
            stride = 1 if i == 0 else 2
            for j in range(n):
                blocks.append(BasicBlock(cin, cout, stride if j == 0 else 1, use_se))
                cin = cout
        self.stages = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stages(self.stem(x))
        return self.fc(self.pool(x).flatten(1))


def build_model(name):
    if name == "simplecnn":
        return SimpleCNN()
    if name == "resnet18":
        return CIFARResNet(width=64, layers=(2, 2, 2, 2), use_se=False)
    if name == "resnet18_se":
        return CIFARResNet(width=64, layers=(2, 2, 2, 2), use_se=True)
    # 紧凑版 ResNet：24/48/96 通道，保留 32x32 首层分辨率
    if name == "resnet_a":
        return CIFARResNet(width=24, layers=(2, 2, 2), use_se=False)
    if name == "resnet_a_se":
        return CIFARResNet(width=24, layers=(2, 2, 2), use_se=True)
    # 4 stage 快速版本：32/64/128/256 通道，主干步长 2
    if name == "resnet_b":
        return CIFARResNet(width=32, layers=(2, 2, 2, 2), use_se=True, stem_stride=2)
    raise ValueError(f"unknown model: {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
