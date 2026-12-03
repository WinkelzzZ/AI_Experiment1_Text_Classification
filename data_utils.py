"""数据加载：CIFAR-10、数据增强、训练/验证集划分。"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_ROOT = "data"
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class Cutout:
    """随机遮挡一个 16x16 的方形区域（在归一化后的张量上置零）。"""

    def __init__(self, size=16):
        self.size = size

    def __call__(self, img):
        h, w = img.shape[1], img.shape[2]
        y = np.random.randint(h)
        x = np.random.randint(w)
        y1, y2 = max(y - self.size // 2, 0), min(y + self.size // 2, h)
        x1, x2 = max(x - self.size // 2, 0), min(x + self.size // 2, w)
        img[:, y1:y2, x1:x2] = 0.0
        return img


def get_transforms(augment=True):
    normalize = transforms.Normalize(MEAN, STD)
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
            Cutout(16),
        ])
    else:
        train_tf = transforms.Compose([transforms.ToTensor(), normalize])
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])
    return train_tf, test_tf


def get_datasets(augment=True, val_size=5000, seed=42):
    train_tf, test_tf = get_transforms(augment)
    train_full = datasets.CIFAR10(DATA_ROOT, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(DATA_ROOT, train=True, download=True, transform=test_tf)
    test_set = datasets.CIFAR10(DATA_ROOT, train=False, download=True, transform=test_tf)

    rng = np.random.RandomState(seed)
    targets = np.array(train_full.targets)
    train_idx, val_idx = [], []
    for c in range(10):
        idx_c = np.where(targets == c)[0]
        rng.shuffle(idx_c)
        n_val = val_size // 10
        val_idx.extend(idx_c[:n_val])
        train_idx.extend(idx_c[n_val:])
    return Subset(train_full, train_idx), Subset(val_full, val_idx), test_set


def get_loaders(batch_size=128, num_workers=8, augment=True, val_size=5000, seed=42):
    train_set, val_set, test_set = get_datasets(augment, val_size, seed)
    common = dict(num_workers=num_workers, pin_memory=False, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_set, batch_size, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, **common)
    return train_loader, val_loader, test_loader
