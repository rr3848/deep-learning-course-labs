# -*- coding: utf-8 -*-
"""
实验二  多元线性回归与逻辑回归
=====================================================================
目标：两个单层模型（3 输入 1 输出）共用一个 train_step，
      在回归与二分类两个任务上各跑三组配置（基线 / 改学习率 / 改批大小），
      共六组，观察同一套训练流程在不同任务与超参数下的行为。

原框架需要在 L2-01 ~ L2-08 共八处 TODO 补全，本文件为补全后的完整实现。

数据：x 1000 个三维样本，各维标准差 1/5/0.2；
      回归 y = 2x1 - 0.5x2 + 4x3 + 1 + 0.2ε；
      分类 y = 1(1.5x1 - 0.4x2 + 3x3 + 0.8ε > 0)。
      打乱后 600 训练 / 200 验证 / 200 测试，标准化只用训练集统计量。
优化：SGD（无动量），默认 lr=0.01 batch=32 30 轮；对照 lr=0.1 与 batch=128。
"""
import json
import os
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
SEED = 42
DEVICE = torch.device("cpu")

CONFIGS = [
    # (任务, tag, lr, batch)
    ("reg", "base",  0.01, 32),
    ("reg", "lr",    0.10, 32),
    ("reg", "batch", 0.01, 128),
    ("bin", "base",  0.01, 32),
    ("bin", "lr",    0.10, 32),
    ("bin", "batch", 0.01, 128),
]
OUTDIRS = {
    ("reg", "base"): "results/l2_reg_base", ("reg", "lr"): "results/l2_reg_lr",
    ("reg", "batch"): "results/l2_reg_batch", ("bin", "base"): "results/l2_bin_base",
    ("bin", "lr"): "results/l2_bin_lr", ("bin", "batch"): "results/l2_bin_batch",
}


# ---------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------
class RegressionModel(nn.Module):
    """3 -> 1 线性层，输出连续实数。"""
    def __init__(self):
        super().__init__()
        # ---- L2-01：3 维输入、1 维输出的线性层 ----
        self.linear = nn.Linear(3, 1)

    def forward(self, x):
        # ---- L2-02：输出压成 [B]，与标签 [B] 对齐 ----
        return self.linear(x).squeeze(-1)


class LogisticModel(nn.Module):
    """3 -> 1 线性层，只返回 logits；sigmoid 交给 BCEWithLogitsLoss。"""
    def __init__(self):
        super().__init__()
        # ---- L2-03：3 维输入、1 维输出的线性层 ----
        self.linear = nn.Linear(3, 1)

    def forward(self, x):
        # ---- L2-04：只返回原始 logits，不在这里加 sigmoid ----
        return self.linear(x).squeeze(-1)


# ---------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------
def make_data():
    n = 1000
    # 各维标准差 1 / 5 / 0.2
    x = torch.zeros(n, 3)
    x[:, 0] = torch.randn(n) * 1.0
    x[:, 1] = torch.randn(n) * 5.0
    x[:, 2] = torch.randn(n) * 0.2
    eps_reg = torch.randn(n)
    eps_bin = torch.randn(n)
    y_reg = 2 * x[:, 0] - 0.5 * x[:, 1] + 4 * x[:, 2] + 1 + 0.2 * eps_reg
    y_bin = (1.5 * x[:, 0] - 0.4 * x[:, 1] + 3 * x[:, 2] + 0.8 * eps_bin > 0).float()

    # ---- L2-05：打乱后 600 训练 / 200 验证 / 200 测试 ----
    perm = torch.randperm(n)
    tr, va, te = perm[:600], perm[600:800], perm[800:]

    # ---- L2-06：标准化只用训练集统计量，避免信息泄漏 ----
    mean = x[tr].mean(dim=0)
    std = x[tr].std(dim=0)
    x = (x - mean) / std
    return x, y_reg, y_bin, tr, va, te


# ---------------------------------------------------------------------
# 共用训练步骤
# ---------------------------------------------------------------------
def train_step(model, xb, yb, criterion, optimizer):
    """清空梯度 -> 前向 -> 标量损失 -> 反向 -> 更新。"""
    # ---- L2-07：一个 batch 的完整训练步骤 ----
    optimizer.zero_grad()
    out = model(xb)
    loss = criterion(out, yb)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def predict(model, x):
    model.eval()
    return model(x)


def mse_metric(model, x, y):
    p = predict(model, x)
    return ((p - y) ** 2).mean().item()


def bin_metrics(model, x, y):
    """返回 准确率/精确率/召回率/F1/AUC 与混淆矩阵。"""
    logits = predict(model, x)
    prob = torch.sigmoid(logits)
    pred = (prob >= 0.5).float()

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)

    # AUC：按概率排序的秩和法（不依赖 sklearn）
    pos = prob[y == 1]; neg = prob[y == 0]
    auc = 0.0
    if len(pos) and len(neg):
        # 两两比较统计正类分数大于负类的比例（并列记 0.5）
        cmp = pos.unsqueeze(1) > neg.unsqueeze(0)
        eq = pos.unsqueeze(1) == neg.unsqueeze(0)
        auc = (cmp.float() + 0.5 * eq.float()).mean().item()
    return {
        "accuracy": acc, "precision": precision, "recall": recall,
        "f1": f1, "auc": auc, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# ---------------------------------------------------------------------
# 单组训练
# ---------------------------------------------------------------------
def run_one(task, lr, batch, epochs=30):
    torch.manual_seed(SEED)
    x, y_reg, y_bin, tr, va, te = make_data()
    if task == "reg":
        model = RegressionModel()
        target = y_reg
        criterion = nn.MSELoss()
    else:
        model = LogisticModel()
        target = y_bin
        # ---- L2-08：分类任务用 BCEWithLogitsLoss（内部合并 sigmoid 与 log）----
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    tr_loss, va_loss, va_acc = [], [], []
    best_va, best_ep, best_state = float("inf"), -1, None
    for ep in range(epochs):
        model.train()
        order = tr[torch.randperm(len(tr))]
        ep_loss = []
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            ep_loss.append(train_step(model, x[idx], target[idx], criterion, optimizer))
        tr_loss.append(sum(ep_loss) / len(ep_loss))

        model.eval()
        with torch.no_grad():
            vl = criterion(model(x[va]), target[va]).item()
        va_loss.append(vl)
        if task == "bin":
            va_acc.append(bin_metrics(model, x[va], target[va])["accuracy"])
        else:
            va_acc.append(None)
        if vl < best_va:
            best_va, best_ep = vl, ep + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    metrics = {"task": task, "lr": lr, "batch": batch, "epochs": epochs,
               "best_epoch": best_ep, "best_val_loss": best_va}
    if task == "reg":
        metrics.update({
            "test_mse": mse_metric(model, x[te], target[te]),
            "final_train_mse": tr_loss[-1],
        })
    else:
        bm = bin_metrics(model, x[te], target[te])
        metrics.update({"test_loss": bm.pop("_", None) or criterion(model(x[te]), target[te]).item(),
                        **bm})
    history = {"train_loss": tr_loss, "val_loss": va_loss, "val_acc": va_acc}
    return metrics, history


def main():
    os.makedirs("results", exist_ok=True)
    all_res = {}
    for task, tag, lr, batch in CONFIGS:
        m, h = run_one(task, lr, batch)
        outdir = OUTDIRS[(task, tag)]
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        with open(os.path.join(outdir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(h, f, ensure_ascii=False, indent=2)
        all_res[(task, tag)] = (m, h)
        print(f"[lab2] {task}/{tag:<5} lr={lr} batch={batch:<3} "
              f"best_ep={m['best_epoch']} best_val={m['best_val_loss']:.4f}")

    # 画六组曲线
    for task in ("reg", "bin"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for (t, tag), (m, h) in all_res.items():
            if t == task:
                ax.plot(range(1, len(h["train_loss"]) + 1), h["val_loss"], label=tag)
        ax.set_xlabel("epoch"); ax.set_ylabel("val loss")
        ax.set_title(f"{task} validation loss"); ax.legend(); ax.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(f"results/l2_{task}_curves.png", dpi=120)
        plt.close(fig)
    print("[lab2] done -> results/")


if __name__ == "__main__":
    main()
