# AI 实验三：CIFAR-10 图像分类

基于 PyTorch 的 CIFAR-10 图像分类实验：从零实现 CNN 基线模型与带 SE 通道注意力的紧凑 ResNet，
包含数据增强、标签平滑、余弦学习率调度、早停等训练策略，并提供混淆矩阵、误分类样本与
Grad-CAM 可视化。

## 目录结构

```
.
├── models.py        # SimpleCNN 基线 / 可配置 CIFARResNet（支持 SE 注意力）
├── data_utils.py    # 数据加载、分层划分训练/验证集、数据增强（裁剪/翻转/Cutout）
├── train.py         # 训练脚本（余弦退火 + warmup、标签平滑、早停、快照保存）
├── evaluate.py      # 测试集评估：混淆矩阵、每类准确率、误分类样本
├── gradcam.py       # Grad-CAM 可解释性可视化
├── plot_curves.py   # 训练曲线绘制（支持多次实验对比）
├── requirements.txt
└── results/         # 训练日志、权重与可视化结果
```

## 环境

- Python 3.12，PyTorch 2.13（CPU 或 CUDA 均可）
- 安装依赖：

```bash
pip install -r requirements.txt
```

## 数据

首次运行 `train.py` 时自动通过 `torchvision.datasets.CIFAR10` 下载（约 170 MB）到 `data/`。
每类按 9:1 分层从 50,000 张训练集中划分 45,000 训练 / 5,000 验证，测试集 10,000 张。

## 复现实验

```bash
# 基线：简单 CNN（无数据增强，Adam）
python train.py --model simplecnn --epochs 6 --optim adam --lr 1e-3 \
    --weight-decay 1e-4 --label-smoothing 0 --warmup 0 --patience 0 \
    --outdir results/baseline_simplecnn

# 主模型：紧凑 ResNet + SE 注意力 + 完整增强策略
python train.py --model resnet_b --epochs 20 --optim sgd --lr 0.1 \
    --weight-decay 5e-4 --warmup 2 --label-smoothing 0.1 --aug \
    --patience 8 --save-every 2 --outdir results/main_resnetb_se

# 消融：基线架构 + 数据增强（同超参、同轮数）
python train.py --model simplecnn --epochs 6 --optim adam --lr 1e-3 \
    --weight-decay 1e-4 --label-smoothing 0 --warmup 0 --patience 0 --aug \
    --outdir results/ablation_simplecnn_aug

# 评估：混淆矩阵 / 每类准确率 / 误分类样本
python evaluate.py --model resnet_b --ckpt results/main_resnetb_se/best.pt \
    --outdir results/main_resnetb_se

# Grad-CAM 可视化
python gradcam.py --model resnet_b --ckpt results/main_resnetb_se/best.pt \
    --outdir results/main_resnetb_se

# 训练曲线对比
python plot_curves.py --runs 基线:results/baseline_simplecnn/history.json \
    主模型:results/main_resnetb_se/history.json --out results/curves.png
```

## 模型与训练策略

| 组件 | 说明 |
| --- | --- |
| SimpleCNN（基线） | 3 个卷积块（两层 3×3 卷积 + BN + ReLU），GAP + 全连接 |
| ResNet-B（主模型） | 4 个 stage，宽度 32/64/128/256，主干步长 2，残差连接 + BN |
| SE 注意力 | 每个残差块后接通道注意力（压缩-激励），自适应重标定通道特征 |
| 数据增强 | RandomCrop(32, padding=4) + RandomHorizontalFlip + Cutout(16) |
| 优化 | SGD + Nesterov 动量 0.9，weight decay 5e-4 |
| 调度 | 2 epoch 线性 warmup + 余弦退火 |
| 正则化 | Label Smoothing 0.1、BN、权重衰减、早停 |

## 结果

| 模型 | 增强 | 参数量 | 轮数 | 验证准确率 | 测试准确率 |
| --- | --- | --- | --- | --- | --- |
| SimpleCNN（基线） | 否 | 0.30M | 6 | 79.02% | 78.06% |
| SimpleCNN + 增强（消融） | 是 | 0.30M | 6 | 75.00% | 74.31% |
| **ResNet-B + SE（本文）** | 是 | 2.82M | 20 | **86.68%** | **86.69%**\* |

\* 主模型测试准确率为水平翻转 TTA 结果，无 TTA 为 85.81%。

![训练曲线](results/figures/curves.png)
![数据增强示例](results/figures/aug_examples.png)
![混淆矩阵](results/figures/confusion_matrix.png)
![误分类样本](results/figures/misclassified.png)
![Grad-CAM](results/figures/gradcam.png)

## 参考

- CIFAR-10 数据集：https://www.cs.toronto.edu/~kriz/cifar.html
- He et al., Deep Residual Learning for Image Recognition, CVPR 2016
- Hu et al., Squeeze-and-Excitation Networks, CVPR 2018
- DeVries & Taylor, Improved Regularization of Convolutional Neural Networks with Cutout, 2017
