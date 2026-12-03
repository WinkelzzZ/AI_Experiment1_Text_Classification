"""Grad-CAM 可视化：展示模型决策关注的区域。

用法：python gradcam.py --model resnet18 --ckpt results/resnet18_aug/best.pt \
         --outdir results/resnet18_aug
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data_utils import MEAN, STD, get_loaders
from evaluate import CLASSES, unnormalize
from models import build_model


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.acts = None
        self.grads = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.acts = out.detach()

    def _save_grad(self, module, gin, gout):
        self.grads = gout[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        out = self.model(x)
        if class_idx is None:
            class_idx = out.argmax(1)
        score = out.gather(1, class_idx.view(-1, 1)).sum()
        score.backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1))
        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[2:],
                            mode="bilinear", align_corners=False).squeeze(1)
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.cpu(), class_idx.cpu()


def overlay(img, cam, cmap="jet", alpha=0.5):
    heat = plt.get_cmap(cmap)(cam)[..., :3]
    return np.clip(alpha * heat + (1 - alpha) * img, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader = get_loaders(num_workers=0)
    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    # 取网络最后一层卷积（最深的语义层）作为 Grad-CAM 目标层
    target = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    cam_fn = GradCAM(model, target)

    # 每个类别取一个正确分类的样本
    picked = {}
    for x, y in test_loader:
        if len(picked) == 10:
            break
        with torch.no_grad():
            pred = model(x.to(device)).argmax(1).cpu()
        for i in range(len(y)):
            c = int(y[i])
            if c not in picked and pred[i] == c:
                picked[c] = x[i]
    xs = torch.stack([picked[c] for c in range(10)]).to(device)
    cams, idx = cam_fn(xs)

    fig, axes = plt.subplots(2, 10, figsize=(11, 2.6))
    for c in range(10):
        img = unnormalize(xs[c].cpu().numpy())
        axes[0, c].imshow(img)
        axes[0, c].set_title(CLASSES[c], fontsize=7)
        axes[0, c].axis("off")
        axes[1, c].imshow(overlay(img, cams[c].numpy()))
        axes[1, c].axis("off")
    fig.tight_layout(pad=0.3)
    out = os.path.join(args.outdir, "gradcam.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
