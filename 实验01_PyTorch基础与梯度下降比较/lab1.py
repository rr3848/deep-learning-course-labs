# -*- coding: utf-8 -*-
"""
实验一  PyTorch 基础与梯度下降比较
=====================================================================
目标：
  1) PyTorch 张量的创建、切片与矩阵乘法（写入 tensor_checks.json）；
  2) 用同一组线性回归数据，分别用「手写解析梯度」和「autograd+SGD」
     两条路径训练，比较最终参数、损失与训练曲线。

原框架需要在 L1-01 ~ L1-08 共八处 TODO 补全，本文件为补全后的完整实现。

环境：Windows + Python 3.12.8 + PyTorch 2.15.0(CPU) + matplotlib 3.10.8
关键信息：seed=42，torch.set_num_threads(2)，x∈[-1,1] 上 200 点，
          y = 3x + 2 + 0.1ε，w=b=0 起步，100 轮，全批量，
          lr ∈ {0.01, 0.1, 0.5}，输出 results/l1_lr001|l1_lr01|l1_lr05。
"""
import json
import os
import math
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
SEED = 42
DEVICE = torch.device("cpu")

# 三组学习率及其输出目录
CONFIGS = [
    ("lr001", 0.01, "results/l1_lr001"),
    ("lr01", 0.10, "results/l1_lr01"),
    ("lr05", 0.50, "results/l1_lr05"),
]


# ---------------------------------------------------------------------
# 一、张量基础运算
# ---------------------------------------------------------------------
def tensor_checks(outdir="results"):
    """创建 3×4 矩阵 a，取第 2 列，算 Gram 矩阵；结果写 JSON 供核对。"""
    os.makedirs(outdir, exist_ok=True)

    # ---- L1-01：创建 3×4 的 float32 矩阵 a = arange(12).reshape(3,4) ----
    a = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    # ---- L1-02：取第 2 列（下标 1），保留第一维，形状 (3,) ----
    second_column = a[:, 1]

    # ---- L1-03：Gram 矩阵 a @ a.T，形状 (3,3)，关于对角线对称 ----
    gram = a @ a.T

    result = {
        "tensor": a.tolist(),
        "second_column": second_column.tolist(),
        "gram": gram.tolist(),
    }
    with open(os.path.join(outdir, "tensor_checks.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 顺带画一张数值展开图
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, mat, title in zip(axes, [a, gram], ["a = arange(12).reshape(3,4)", "Gram = a @ a.T"]):
        ax.imshow(mat.numpy(), cmap="Blues")
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", color="red")
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "tensor_gram.png"), dpi=120)
    plt.close(fig)
    return result


# ---------------------------------------------------------------------
# 二、数据
# ---------------------------------------------------------------------
def make_data():
    """x 为 [-1,1] 上等距 200 点；y = 3x + 2 + 0.1ε，ε~N(0,1)。"""
    x = torch.linspace(-1, 1, 200, dtype=torch.float32)
    torch.manual_seed(SEED)               # 与报告一致：先消耗 seed 的正态随机数生成 y
    eps = torch.randn(200, dtype=torch.float32)
    y = 3.0 * x + 2.0 + 0.1 * eps
    return x, y


# ---------------------------------------------------------------------
# 三、手写梯度下降（不使用 autograd / optimizer）
# ---------------------------------------------------------------------
def train_manual(x, y, lr=0.1, epochs=100):
    """
    L = mean((xw+b-y)^2)
    dL/dw = 2*mean(e*x),  dL/db = 2*mean(e),  e = xw+b-y
    全批量、w=b=0 起步；history 记录「更新之前」的损失（与报告口径一致）。
    """
    w = torch.tensor(0.0, dtype=torch.float32)
    b = torch.tensor(0.0, dtype=torch.float32)
    history = []
    for _ in range(epochs):
        e = x * w + b - y
        loss = (e * e).mean()
        history.append(loss.item())
        # ---- L1-04：手写解析梯度并更新 ----
        grad_w = 2.0 * (e * x).mean()
        grad_b = 2.0 * e.mean()
        with torch.no_grad():
            w -= lr * grad_w
            b -= lr * grad_b
    return float(w), float(b), history


# ---------------------------------------------------------------------
# 四、autograd + torch.optim.SGD
# ---------------------------------------------------------------------
def train_autograd(x, y, lr=0.1, epochs=100):
    """同一份数据、同一初值、同一学习率；用计算图自动求梯度。"""
    # ---- L1-05：把 w、b 设为 requires_grad=True 的零张量 ----
    w = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.SGD([w, b], lr=lr)
    history = []
    for _ in range(epochs):
        # ---- L1-06：清空梯度（漏掉会导致梯度累加、曲线先降后升）----
        optimizer.zero_grad()
        e = x * w + b - y
        loss = (e * e).mean()
        history.append(loss.item())
        # ---- L1-07：反向传播 + 参数更新 ----
        loss.backward()
        optimizer.step()
    return float(w.detach()), float(b.detach()), history


# ---------------------------------------------------------------------
# 五、解析对照（海森矩阵特征值 -> 指数衰减）
# ---------------------------------------------------------------------
def analytic_curve(x, y, lr, epochs=100, w0=0.0, b0=0.0):
    """
    对称 x 使 E[x]=0, E[x^2]=mean(x^2)，H=2[[Ex^2,Ex],[Ex,1]]。
    偏差按 (1-lr*lambda) 衰减，返回解析预测损失序列与最优解。
    """
    # 最小二乘最优解
    Ex = x.mean().item()
    Ex2 = (x * x).mean().item()
    Exy = (x * y).mean().item()
    Ey = y.mean().item()
    denom = Ex2 - Ex * Ex
    w_star = (Exy - Ex * Ey) / denom
    b_star = Ey - w_star * Ex
    lam_w = 2.0 * Ex2
    lam_b = 2.0
    sigma2 = ((y - (w_star * x + b_star)) ** 2).mean().item()

    pred = []
    for k in range(epochs):
        dw = (w0 - w_star) * (1 - lr * lam_w) ** k
        db = (b0 - b_star) * (1 - lr * lam_b) ** k
        pred.append(sigma2 + dw * dw * Ex2 + db * db)
    return pred, w_star, b_star, lam_w, lam_b, sigma2


# ---------------------------------------------------------------------
# 六、单组配置：训练 + 断言 + 落盘
# ---------------------------------------------------------------------
def run_one(x, y, lr, outdir, tag, epochs=100):
    os.makedirs(outdir, exist_ok=True)
    w_m, b_m, h_m = train_manual(x, y, lr, epochs)
    w_a, b_a, h_a = train_autograd(x, y, lr, epochs)

    # ---- L1-08：用带绝对容差的 allclose 比较两条路径（浮点累加次序差 ~1e-7）----
    assert math.isclose(w_m, w_a, abs_tol=1e-5), (tag, "w mismatch", w_m, w_a)
    assert math.isclose(b_m, b_a, abs_tol=1e-5), (tag, "b mismatch", b_m, b_a)

    pred, w_star, b_star, lam_w, lam_b, sigma2 = analytic_curve(x, y, lr, epochs)
    max_curve_diff = max(abs(a - b) for a, b in zip(h_m, h_a))

    metrics = {
        "tag": tag, "lr": lr, "epochs": epochs,
        "w_manual": w_m, "w_auto": w_a, "b_manual": b_m, "b_auto": b_a,
        "w_diff": abs(w_m - w_a), "b_diff": abs(b_m - b_a),
        "mse_manual": h_m[-1], "mse_auto": h_a[-1],
        "max_curve_diff": max_curve_diff,
        "w_star": w_star, "b_star": b_star,
        "lambda_w": lam_w, "lambda_b": lam_b, "sigma2": sigma2,
        "init_loss": h_m[0],
    }
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    history = {"manual": h_m, "auto": h_a, "analytic": pred}
    with open(os.path.join(outdir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    return metrics, history


# ---------------------------------------------------------------------
# 七、绘图
# ---------------------------------------------------------------------
def plot_loss_curves(all_histories, outdir="results"):
    fig, ax = plt.subplots(figsize=(8, 5))
    for tag, h in all_histories.items():
        ax.plot(range(1, len(h["manual"]) + 1), h["manual"], label=f"lr={tag} (manual)")
    ax.axhline(0.05, ls="--", color="gray", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (log)")
    ax.set_title("Learning-rate comparison"); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "loss_curves.png"), dpi=120)
    plt.close(fig)


def plot_analytic(metrics_histories, outdir="results"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for tag, (m, h) in metrics_histories.items():
        ep = range(1, len(h["manual"]) + 1)
        axes[0].plot(ep, h["manual"], label=f"{tag} measured")
        axes[0].plot(ep, h["analytic"], "--", label=f"{tag} analytic")
    axes[0].set_yscale("log"); axes[0].set_title("measured vs analytic"); axes[0].legend()
    for tag, (m, h) in metrics_histories.items():
        # 偏差绝对值（对数）
        eps_arr = []
        for k in range(1, len(h["manual"]) + 1):
            dw = abs((0 - m["w_star"]) * (1 - m["lr"] * m["lambda_w"]) ** k)
            db = abs((0 - m["b_star"]) * (1 - m["lr"] * m["lambda_b"]) ** k)
            eps_arr.append(dw + db)
        axes[1].plot(range(1, len(eps_arr) + 1), eps_arr, label=tag)
    axes[1].set_yscale("log"); axes[1].set_title("parameter distance (theory)"); axes[1].legend()
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "analytic.png"), dpi=120)
    plt.close(fig)


def plot_fit(x, y, metrics_histories, outdir="results"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x.tolist(), y.tolist(), s=10, alpha=.5, label="samples")
    xs = torch.linspace(-1, 1, 50)
    for tag, (m, _) in metrics_histories.items():
        ax.plot(xs.tolist(), (m["w_manual"] * xs + m["b_manual"]).tolist(), label=f"lr={tag}")
    ax.plot(xs.tolist(), (3.0 * xs + 2.0).tolist(), "k:", label="true 3x+2")
    ax.legend(); ax.grid(alpha=.3); ax.set_title("fitted lines")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fit_lines.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------
def main():
    os.makedirs("results", exist_ok=True)
    tensor_checks("results")
    x, y = make_data()

    all_histories = {}
    metrics_histories = {}
    summary = {"init_loss": ((y) ** 2).mean().item(), "seed": SEED, "n": len(x)}
    for tag, lr, outdir in CONFIGS:
        m, h = run_one(x, y, lr, outdir, tag)
        all_histories[tag] = h
        metrics_histories[tag] = (m, h)
        print(f"[lab1] lr={lr:<5} w={m['w_manual']:.4f} b={m['b_manual']:.4f} "
              f"MSE={m['mse_manual']:.6f} maxdiff={m['max_curve_diff']:.2e}")

    with open("results/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    plot_loss_curves(all_histories)
    plot_analytic(metrics_histories)
    plot_fit(x, y, metrics_histories)
    print("[lab1] done -> results/")


if __name__ == "__main__":
    main()
