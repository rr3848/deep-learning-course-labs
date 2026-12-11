# -*- coding: utf-8 -*-
"""
实验四  RNN 与 LSTM 字符级文本生成
=====================================================================
字符查嵌入表(32维) -> 循环层(RNN 或 LSTM, 隐藏64维, 1层) ->
线性层投影到词表大小，得到"下一个字符"的打分。
训练：长度 seq_len 的窗口为一条样本，输入与目标错开一位，
      损失是 T 个时间步交叉熵的平均；梯度裁剪到 1.0。
生成：softmax 后按温度采样，逐字符回灌。

原框架需要在 L4-01 ~ L4-10 共十处 TODO 补全，本文件为补全后的完整实现。

困惑度 PPL = exp(loss)；词表约 118 项时乱猜 PPL≈118。
三组配置：RNN-24 / LSTM-24 / LSTM-48；Adam lr=0.003 batch=32 10轮。

语料 corpus.txt 为按实验记录句式整理的中文文本（约 545 行 / 1 万字 / 117 字符），
规模与报告中的语料相当，保证 10 轮训练有足够的更新次数。
"""
import json
import os
import math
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

EMBED_DIM = 32
HIDDEN = 64
N_LAYERS = 1
LR = 0.003
BATCH = 32
EPOCHS = 10
PROMPT = "今天"
TEMPERATURE = 0.8
GEN_LEN = 100

CONFIGS = [
    ("rnn24", "rnn", 24),
    ("lstm24", "lstm", 24),
    ("lstm48", "lstm", 48),
]


# ---------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------
def load_corpus(path="corpus.txt"):
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    n = len(lines)
    tr = lines[:int(n * 0.7)]
    va = lines[int(n * 0.7):int(n * 0.85)]
    te = lines[int(n * 0.85):]
    # 词表只取训练段出现过的字符 + <unk>
    chars = sorted(set("".join(tr)))
    itoc = {i: c for i, c in enumerate(chars)}
    ctoi = {c: i for i, c in itoc.items()}
    unk = len(chars)
    def encode(text):
        return [ctoi.get(c, unk) for c in text]
    return tr, va, te, itoc, ctoi, unk, chars


def encode_lines(lines, ctoi, unk):
    return [[ctoi.get(c, unk) for c in ln] for ln in lines]


# ---------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------
class CharModel(nn.Module):
    def __init__(self, vocab_size, rnn_type="rnn"):
        super().__init__()
        # ---- L4-01：嵌入层 118 x 32 ----
        self.embed = nn.Embedding(vocab_size, EMBED_DIM)
        # ---- L4-02：循环层 RNN 或 LSTM，输入32 隐藏64 一层 ----
        rnn_cls = nn.RNN if rnn_type == "rnn" else nn.LSTM
        self.rnn = rnn_cls(EMBED_DIM, HIDDEN, N_LAYERS, batch_first=True)
        # ---- L4-03：输出层 64 -> 词表大小 ----
        self.fc = nn.Linear(HIDDEN, vocab_size)
        self.rnn_type = rnn_type

    def forward(self, x, hidden=None):
        emb = self.embed(x)                       # [B,T,E]
        out, hidden = self.rnn(emb, hidden)       # [B,T,H]
        logits = self.fc(out)                     # [B,T,V]
        return logits, hidden

    def init_hidden(self, batch=1):
        if self.rnn_type == "lstm":
            return (torch.zeros(N_LAYERS, batch, HIDDEN),
                    torch.zeros(N_LAYERS, batch, HIDDEN))
        return torch.zeros(N_LAYERS, batch, HIDDEN)


# ---------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------
def build_loader(lines, ctoi, unk, seq_len, batch=BATCH, shuffle=True):
    ids = encode_lines(lines, ctoi, unk)
    # 把各行连成一段（用句号字符分隔）
    sep = ctoi.get("。", unk)
    flat = []
    for ln in ids:
        flat.extend(ln + [sep])
    windows = []
    for i in range(0, len(flat) - seq_len, seq_len):
        windows.append(flat[i:i + seq_len + 1])
    X = torch.tensor([w[:-1] for w in windows], dtype=torch.long)
    Y = torch.tensor([w[1:] for w in windows], dtype=torch.long)
    return DataLoader(TensorDataset(X, Y), batch_size=batch, shuffle=shuffle), len(windows)


def train_epoch(model, loader, optimizer):
    model.train()
    total, nb = 0.0, 0
    for xb, yb in loader:
        # 每个滑窗是独立样本，hidden 从零开始（不跨 batch 传递，
        # 否则 batch 大小变化时维度不匹配，且会把不相邻窗口错误相连）
        optimizer.zero_grad()
        logits, _ = model(xb, None)
        # ---- L4-04：logits [B,T,V] -> [B,V,T] 适配 CrossEntropy ----
        loss = F.cross_entropy(logits.permute(0, 2, 1), yb)
        loss.backward()
        # ---- L4-05：梯度裁剪到 1.0，防止长序列梯度爆炸 ----
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item(); nb += 1
    return total / max(nb, 1)


def detach_hidden(h):
    if h is None:
        return None
    if isinstance(h, tuple):
        return tuple(x.detach() for x in h)
    return h.detach()


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, nb = 0.0, 0
    for xb, yb in loader:
        logits, _ = model(xb, None)
        loss = F.cross_entropy(logits.permute(0, 2, 1), yb)
        total += loss.item(); nb += 1
    return total / max(nb, 1)


def fit(name, seq_len):
    torch.manual_seed(SEED)
    tr, va, te, itoc, ctoi, unk, chars = load_corpus()
    rnn_type = "rnn" if name == "rnn24" else "lstm"
    model = CharModel(len(chars) + 1, rnn_type=rnn_type)
    tr_loader, n_tr = build_loader(tr, ctoi, unk, seq_len, shuffle=True)
    va_loader, n_va = build_loader(va, ctoi, unk, seq_len, shuffle=False)
    te_loader, n_te = build_loader(te, ctoi, unk, seq_len, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    hist = {"train_loss": [], "val_loss": [], "val_ppl": []}
    best_va, best_ep, best_state = float("inf"), -1, None
    for ep in range(EPOCHS):
        tl = train_epoch(model, tr_loader, optimizer)
        vl = evaluate(model, va_loader)
        hist["train_loss"].append(tl); hist["val_loss"].append(vl)
        hist["val_ppl"].append(math.exp(min(vl, 20)))
        if vl < best_va:
            best_va, best_ep = vl, ep + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # 保存最佳权重，供生成与温度扫描复用
    os.makedirs(f"results/{name}", exist_ok=True)
    torch.save(best_state, f"results/{name}/best.pt")
    te_loss = evaluate(model, te_loader)
    return model, hist, {
        "name": name, "rnn_type": rnn_type, "seq_len": seq_len,
        "vocab": len(chars) + 1, "params": sum(p.numel() for p in model.parameters()),
        "n_train_windows": n_tr, "n_val_windows": n_va, "n_test_windows": n_te,
        "best_epoch": best_ep, "best_val_loss": best_va,
        "test_loss": te_loss, "test_ppl": math.exp(min(te_loss, 20)),
    }, itoc, ctoi, unk


# ---------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------
@torch.no_grad()
def generate(model, itoc, ctoi, unk, prompt=PROMPT, length=GEN_LEN,
             temperature=TEMPERATURE, seed=SEED, seq_len=24):
    torch.manual_seed(seed)
    model.eval()
    tokens = [ctoi.get(c, unk) for c in prompt]
    out = list(prompt)
    hidden = None
    for _ in range(length):
        x = torch.tensor([tokens[-seq_len:]], dtype=torch.long)
        logits, hidden = model(x, hidden)
        # ---- L4-06：取最后时间步的 logits ----
        last = logits[0, -1]
        # ---- L4-07：温度缩放后 softmax，再按概率采样（不是 argmax）----
        probs = F.softmax(last / temperature, dim=-1)
        idx = torch.multinomial(probs, 1).item()
        # ---- L4-08：把新字符回灌到输入，并保持 hidden 状态 ----
        tokens.append(idx)
        out.append(itoc.get(idx, "<unk>"))
    return "".join(out)


def self_perplexity(model, text, itoc, ctoi, unk, seq_len=24):
    """用模型给生成文本打分，返回困惑度。"""
    ids = [ctoi.get(c, unk) for c in text]
    if len(ids) < seq_len + 1:
        return float("inf")
    total, nb = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - seq_len, seq_len):
            w = ids[i:i + seq_len + 1]
            x = torch.tensor([w[:-1]]); y = torch.tensor([w[1:]])
            logits, _ = model(x, None)
            total += F.cross_entropy(logits.permute(0, 2, 1), y).item(); nb += 1
    return math.exp(min(total / max(nb, 1), 20))


def main():
    os.makedirs("results", exist_ok=True)
    summary = {}
    all_hist = {}
    for name, rnn_type, seq_len in CONFIGS:
        outdir = f"results/{name}"
        os.makedirs(outdir, exist_ok=True)
        model, hist, metrics, itoc, ctoi, unk = fit(name, seq_len)
        all_hist[name] = (metrics, hist)
        # 三条固定种子生成
        gens = []
        for seed in (42, 43, 44):
            txt = generate(model, itoc, ctoi, unk, seed=seed, seq_len=seq_len)
            gens.append({"seed": seed, "text": txt,
                         "ppl": self_perplexity(model, txt, itoc, ctoi, unk, seq_len)})
        with open(os.path.join(outdir, "generated.txt"), "w", encoding="utf-8") as f:
            for g in gens:
                f.write(f"seed={g['seed']} ppl={g['ppl']:.3f}\n{g['text']}\n\n")
        metrics["gen_mean_ppl"] = sum(g["ppl"] for g in gens) / len(gens)
        with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        with open(os.path.join(outdir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, indent=2)
        summary[name] = metrics
        print(f"[lab4] {name:<7} {rnn_type}-seq{seq_len} params={metrics['params']} "
              f"test_ppl={metrics['test_ppl']:.3f} gen_ppl={metrics['gen_mean_ppl']:.3f}")

    # 温度扫描（RNN-24）：复用已保存的最佳权重
    tr, va, te, itoc, ctoi, unk, chars = load_corpus()
    rnn_model = CharModel(len(chars) + 1, rnn_type="rnn")
    wpath = "results/rnn24/best.pt"
    if os.path.exists(wpath):
        rnn_model.load_state_dict(torch.load(wpath, map_location="cpu"))
    temp_rows = []
    for temp in (0.4, 0.6, 0.8, 1.2, 1.6):
        ppls = []
        for seed in (42, 43, 44):
            txt = generate(rnn_model, itoc, ctoi, unk, temperature=temp, seed=seed, seq_len=24)
            ppls.append(self_perplexity(rnn_model, txt, itoc, ctoi, unk, 24))
        temp_rows.append({"temperature": temp, "mean_ppl": sum(ppls) / len(ppls)})
    with open("results/temperature_scan.json", "w", encoding="utf-8") as f:
        json.dump(temp_rows, f, ensure_ascii=False, indent=2)

    # 画困惑度曲线（复用训练时收集的历史，不重复训练）
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, (_, hist) in all_hist.items():
        ax.plot(range(1, len(hist["val_ppl"]) + 1), hist["val_ppl"], label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("val perplexity"); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("results/ppl_curves.png", dpi=120); plt.close(fig)
    print("[lab4] done -> results/")


if __name__ == "__main__":
    main()
