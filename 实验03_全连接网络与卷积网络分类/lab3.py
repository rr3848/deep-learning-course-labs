# -*- coding: utf-8 -*-
"""
实验三  全连接网络与卷积网络分类
=====================================================================
两类模型：
  * 鸢尾花：单隐层全连接网络 4 -> hidden -> 3，中间 ReLU（hidden=16/32）；
  * MNIST / CIFAR-10：小型 CNN（两层 3x3 卷积 + 两次 2x2 最大池化 +
    AdaptiveAvgPool2d 到 4x4 + 全连接 10 类）。
损失统一 CrossEntropyLoss（logits + 整数标签），优化器 Adam lr=1e-3，
batch=32，seed=42，CPU。鸢尾花 100 轮；图像 5 轮。

原框架需要在 L3-01 ~ L3-09 共九处 TODO 补全，本文件为补全后的完整实现。

注意：IrisMLP 必须有 ReLU（否则两层线性等价一层，准确率卡 0.65）。
"""
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
SEED = 42
DEVICE = torch.device("cpu")
LR = 1e-3
BATCH = 32


# ---------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------
class IrisMLP(nn.Module):
    """4 -> hidden -> 3 单隐层全连接网络。"""
    def __init__(self, hidden=16):
        super().__init__()
        # ---- L3-01：两层线性，维度 4->hidden->3 ----
        self.fc1 = nn.Linear(4, hidden)
        self.fc2 = nn.Linear(hidden, 3)

    def forward(self, x):
        # ---- L3-02：隐层后必须加 ReLU 激活 ----
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class SmallCNN(nn.Module):
    """两层 3x3 卷积 + 池化 + 自适应池化到 4x4 + 全连接 10 类。"""
    def __init__(self, in_channels=1):
        super().__init__()
        # ---- L3-03：两个 3x3 卷积，padding=1 保持宽高 ----
        self.conv1 = nn.Conv2d(in_channels, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        # ---- L3-04：2x2 最大池化，宽高各减半 ----
        self.pool = nn.MaxPool2d(2)
        # ---- L3-05：自适应平均池化统一到 4x4 ----
        self.adapt = nn.AdaptiveAvgPool2d((4, 4))
        # ---- L3-06：展平后 32*4*4 = 512 维，接 10 类 ----
        self.fc = nn.Linear(32 * 4 * 4, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 28->14 / 32->16
        x = self.pool(F.relu(self.conv2(x)))   # 14->7  / 16->8
        x = self.adapt(x)                       # -> 4x4
        x = x.reshape(x.size(0), -1)            # -> 512
        return self.fc(x)


# ---------------------------------------------------------------------
# 通用训练 / 评估
# ---------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
        n += len(yb)
    return total / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        total += criterion(logits, yb).item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        n += len(yb)
    return total / n, correct / n


def fit(model, train_ds, val_ds, epochs=100, batch=32):
    # ---- L3-07：CrossEntropyLoss + Adam ----
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    tr_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    va_loader = DataLoader(val_ds, batch_size=batch, shuffle=False)
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_va, best_ep, best_state = float("inf"), -1, None
    for ep in range(epochs):
        tl = train_one_epoch(model, tr_loader, optimizer, criterion)
        vl, vacc = evaluate(model, va_loader, criterion)
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["val_acc"].append(vacc)
        if vl < best_va:
            best_va, best_ep = vl, ep + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return hist, best_ep, best_va


# ---------------------------------------------------------------------
# 鸢尾花（用 sklearn 加载；samples 4 维、3 类）
# ---------------------------------------------------------------------
def load_iris():
    from sklearn.datasets import load_iris as sk_load_iris
    from sklearn.model_selection import train_test_split
    data = sk_load_iris()
    X = torch.tensor(data.data, dtype=torch.float32)
    y = torch.tensor(data.target, dtype=torch.long)
    # 分层 90/30/30
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=60, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=30, stratify=ytmp, random_state=SEED)
    mean, std = Xtr.mean(0), Xtr.std(0)
    Xtr, Xva, Xte = (Xtr - mean) / std, (Xva - mean) / std, (Xte - mean) / std
    return (TensorDataset(Xtr, ytr), TensorDataset(Xva, yva), TensorDataset(Xte, yte))


def run_iris(hidden=16, epochs=100, outdir="results/iris_h16"):
    os.makedirs(outdir, exist_ok=True)
    torch.manual_seed(SEED)
    tr, va, te = load_iris()
    # ---- L3-08：实例化隐藏层大小为 hidden 的 IrisMLP ----
    model = IrisMLP(hidden=hidden)
    hist, best_ep, best_va = fit(model, tr, va, epochs=epochs)
    te_loss, te_acc = evaluate(model, DataLoader(te, batch_size=32), nn.CrossEntropyLoss())

    # 混淆矩阵
    tm, tn = 0, 0
    conf = torch.zeros(3, 3, dtype=torch.int32)
    with torch.no_grad():
        for xb, yb in DataLoader(te, batch_size=32):
            pred = model(xb).argmax(1)
            for p, t in zip(pred.tolist(), yb.tolist()):
                conf[t, p] += 1
    metrics = {"dataset": "iris", "hidden": hidden, "params": sum(p.numel() for p in model.parameters()),
               "best_epoch": best_ep, "best_val_loss": best_va, "test_loss": te_loss,
               "test_acc": te_acc, "confusion": conf.tolist()}
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)
    return metrics, hist


# ---------------------------------------------------------------------
# MNIST / CIFAR-10
# ---------------------------------------------------------------------
def load_image_dataset(name, limit=5000):
    from torchvision import datasets, transforms
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) if name == "mnist"
        else transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    if name == "mnist":
        full = datasets.MNIST("data", train=True, download=True, transform=tf)
        test = datasets.MNIST("data", train=False, download=True, transform=tf)
        in_ch = 1
    else:
        full = datasets.CIFAR10("data", train=True, download=True, transform=tf)
        test = datasets.CIFAR10("data", train=False, download=True, transform=tf)
        in_ch = 3
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(full), generator=g).tolist()
    tr_idx, va_idx = perm[:limit], perm[limit:2 * limit]

    def take(ds, idx):
        # 用 Subset + DataLoader 批量取，避免逐张 ds[i] 触发 PIL 解码（CIFAR 尤其慢）
        from torch.utils.data import Subset
        sub = Subset(ds, idx)
        loader = DataLoader(sub, batch_size=256, shuffle=False, num_workers=0)
        xs, ys = [], []
        for xb, yb in loader:
            xs.append(xb); ys.append(yb)
        return TensorDataset(torch.cat(xs, 0), torch.cat(ys, 0))

    return take(full, tr_idx), take(full, va_idx), test, in_ch


def run_image(name, epochs=5, limit=5000, outdir="results/mnist"):
    os.makedirs(outdir, exist_ok=True)
    torch.manual_seed(SEED)
    tr, va, te, in_ch = load_image_dataset(name, limit=limit)
    # ---- L3-09：按输入通道数实例化 SmallCNN ----
    model = SmallCNN(in_channels=in_ch)
    hist, best_ep, best_va = fit(model, tr, va, epochs=epochs)
    te_loss, te_acc = evaluate(model, DataLoader(te, batch_size=64), nn.CrossEntropyLoss())
    metrics = {"dataset": name, "in_channels": in_ch,
               "params": sum(p.numel() for p in model.parameters()),
               "best_epoch": best_ep, "best_val_loss": best_va,
               "test_loss": te_loss, "test_acc": te_acc}
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)
    return metrics, hist


def plot_curves(all_hist, outdir="results"):
    for tag, hist in all_hist.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(1, len(hist["train_loss"]) + 1), hist["train_loss"], label="train")
        ax.plot(range(1, len(hist["val_loss"]) + 1), hist["val_loss"], label="val")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title(tag); ax.legend(); ax.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"l3_{tag}_loss.png"), dpi=120)
        plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    all_hist = {}
    for hidden, tag in [(16, "iris_h16"), (32, "iris_h32")]:
        m, h = run_iris(hidden=hidden, outdir=f"results/{tag}")
        all_hist[tag] = h
        print(f"[lab3] iris hidden={hidden} params={m['params']} test_acc={m['test_acc']:.3f}")
    for name in ("mnist", "cifar10"):
        try:
            m, h = run_image(name, outdir=f"results/{name}")
            all_hist[name] = h
            print(f"[lab3] {name} params={m['params']} test_acc={m['test_acc']:.3f}")
        except Exception as e:
            print(f"[lab3] {name} skipped: {e}")
    plot_curves(all_hist)
    print("[lab3] done -> results/")


if __name__ == "__main__":
    main()
