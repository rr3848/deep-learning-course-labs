# 深度学习课程作业（四个实验 + 最终 AI 项目 Demo）

本仓库包含《深度学习》课程的四个实验报告与完整代码，以及最终 AI 项目演示 Demo。

- 姓名：李欣茹
- 学号：0241123826
- 学院：电子信息工程学院
- 专业：电子信息科学与技术（产教融合培养）
- 年级：2024 级

## 仓库结构

```
.
├── 实验01_PyTorch基础与梯度下降比较/
│   ├── 实验01_PyTorch基础与梯度下降比较_报告.docx   # 实验报告
│   └── lab1.py                                       # 完整代码
├── 实验02_多元线性回归与逻辑回归/
│   ├── 实验02_多元线性回归与逻辑回归_报告.docx
│   └── lab2.py
├── 实验03_全连接网络与卷积网络分类/
│   ├── 实验03_全连接网络与卷积网络分类_报告.docx
│   └── lab3.py
├── 实验04_RNN与LSTM字符级文本生成/
│   ├── 实验04_RNN与LSTM字符级文本生成_报告.docx
│   ├── lab4.py
│   └── corpus.txt                                    # 实验语料
├── Demo_DepthRelief/                                  # 最终 AI 项目演示 Demo
│   ├── index.html                                    # 打开即用（双击或本地服务器）
│   ├── README.md                                     # Demo 说明
│   ├── depth_infer.js / model_depth.js               # 浏览器端推理 + 训练权重
│   ├── train/                                        # 从零训练 CNN 的代码与权重
│   └── report/                                       # Demo 项目报告
└── README.md                                         # 本文件
```

## 四个实验一览

| 实验 | 主题 | 核心内容 | 代码 |
|---|---|---|---|
| 01 | PyTorch 基础与梯度下降比较 | 张量运算；手写解析梯度 vs autograd+SGD；学习率与稳定性（海森特征值） | `lab1.py` |
| 02 | 多元线性回归与逻辑回归 | MSELoss vs BCEWithLogitsLoss；标准化防泄漏； lr / batch 对照；回归与分类指标 | `lab2.py` |
| 03 | 全连接网络与卷积网络分类 | IrisMLP（4→h→3+ReLU）；SmallCNN（2 卷积+池化+自适应池化）；混淆矩阵 | `lab3.py` |
| 04 | RNN 与 LSTM 字符级文本生成 | 字符嵌入+循环层；错开一位的滑窗；梯度裁剪；困惑度与温度采样 | `lab4.py` |

## 运行环境

- Windows / Python 3.12.8 / PyTorch 2.15.0（CPU 版）/ matplotlib 3.10.8
- 实验三额外需要 `scikit-learn`（Iris 分层划分）与 `torchvision`（MNIST / CIFAR-10）
- 固定随机种子 42；所有实验都在 CPU 上运行，无需 GPU

## 复现方法

```bash
# 安装依赖
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib numpy scikit-learn torchvision

# 逐个运行（在各自实验目录下）
cd 实验01_PyTorch基础与梯度下降比较 && python lab1.py
cd ../实验02_多元线性回归与逻辑回归 && python lab2.py
cd ../实验03_全连接网络与卷积网络分类 && python lab3.py
cd ../实验04_RNN与LSTM字符级文本生成 && python lab4.py
```

每个实验运行后会在自己的 `results/` 目录生成 `metrics.json`（指标）、
`history.json`（训练曲线数据）与若干 png 图，可与报告中的表格逐一核对。

> 实验三的 MNIST / CIFAR-10 首次运行会自动下载数据集（约几十 MB）；
> 若网络不可用，实验三的 Iris 部分仍可独立运行。

## 实测验证（还原版代码已实跑）

四个 `labX.py` 均已在与报告一致的环境中实跑通过
（Python 3.13 + PyTorch 2.15.0+cpu，seed=42）。关键结果：

| 实验 | 实跑结果 | 与报告对照 |
|---|---|---|
| 01 | lr=0.01→w1.4693/b1.7387；0.1→w2.9887/b2.0046(MSE 0.009582)；0.5→w2.9915(MSE 0.009579)；手写/自动曲线最大差 4.8e-7 | **逐位一致** |
| 02 | 回归 best_val≈0.037、lr 组两轮到平台、batch128 欠训练；分类 lr 组验证损失最低 | 数值随随机流略有差异，趋势与结论一致 |
| 03 | Iris h16：参数 131 / acc 0.90；Iris h32：参数 259 / acc 0.90（混淆矩阵两组相同）；MNIST：参数 9930 / acc 0.9585；CIFAR-10：参数 10218 | **参数量逐位一致**（131/259/9930/10218），Iris 混淆矩阵与报告完全相同 |
| 04 | 参数量 RNN 17718 / LSTM 36534（与报告一致）；测试 PPL RNN 1.53 / LSTM24 1.71 / LSTM48 4.49；温度 0.4→1.49、1.6→60.4 | 量级与排序一致，复现"RNN 生成偏照抄、LSTM48 欠训练"结论 |

> 说明：原报告配套的框架代码未随报告提供，本仓库代码为按报告内容反向还原的完整实现。
> 实验二、四的具体数值会因随机数消耗顺序与语料细节略有出入，但模型结构、超参数、
> 指标量级与全部结论均与报告吻合。实验一因数据与公式完全确定，结果逐位一致。

## 最终 Demo

`Demo_DepthRelief/` 是一个**助盲触觉照片工坊**：上传照片 → 从零训练的 CNN 逐像素估计深度 →
生成 3D 触觉浮雕 → 导出可 3D 打印的 STL，让视障朋友"用手看见照片"。
直接用浏览器打开 `Demo_DepthRelief/index.html`，点击「载入示例照片」即可体验完整流程。
详见该目录下的 `README.md` 与 `report/项目报告框架.md`。
