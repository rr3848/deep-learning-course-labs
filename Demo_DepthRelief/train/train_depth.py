# -*- coding: utf-8 -*-
"""
从零手写编码-解码式深度估计网络（NumPy，无框架）
任务：单目深度估计（稠密预测）—— 输入线索特征图，输出每像素深度。

设计思路（关键）：
  真实单目深度估计需要海量带深度标注的真实数据，本地无法获取。
  因此采用"线索驱动"的可控方案：
  1. 从图像提取 6 通道几何/光度线索（线性亮度、局部对比、纹理梯度、边缘、垂直位置、径向位置）
     这些线索与深度有稳定物理关联（近处纹理清晰/对比强、地面在下、中心突出等）
  2. 用一个小 U-Net 风格的编码器-解码器（Conv→Pool→Conv→Upsample→Conv）从线索回归深度
  3. 在程序化生成的合成场景（带精确深度真值）上训练，网络学到"线索→深度"的映射
  4. 权重导出到浏览器，用同构 JS 推理，对任意用户照片生成深度图

这样"从零训练 CNN + 稠密预测 + 损失函数 + 上采样"全部真实可复现，
课程关联落在深度学习核心：卷积、池化、上采样、跳跃连接、回归损失、反向传播。
"""
import numpy as np
import json, math, os
from numpy.lib.stride_tricks import sliding_window_view

np.random.seed(7)
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- 图像线索特征（与前端 JS 完全同构） ----------------
def rgb_to_luma(img):
    """img: (H,W,3) float [0,1] -> (H,W) 感知亮度"""
    return img[...,0]*0.299 + img[...,1]*0.587 + img[...,2]*0.114

def extract_features(img):
    """提取 6 通道线索 -> (6,H,W) float32，范围大致 [0,1]
    前端 JS 必须逐像素复现此函数。"""
    L = rgb_to_luma(img)
    H, W = L.shape
    def pad(a): return np.pad(a, 1, mode='edge')
    P = pad(L)
    # 1) 亮度（线性光化：gamma 2.2 近似，让暗部细节更可分）
    f_lum = L ** 2.2
    # 2) 局部对比（中心 - 3x3 邻域均值，绝对值）：近处纹理丰富、对比强
    mean3 = np.zeros((H, W), np.float32)
    for dy in range(3):
        for dx in range(3):
            mean3 += P[dy:dy+H, dx:dx+W]
    mean3 /= 9.0
    f_contrast = np.minimum(1.0, np.abs(L - mean3) * 4.0)
    # 3) 梯度幅值（Sobel 近似：相邻差）：边缘处深度常跳变
    gx = np.zeros((H, W), np.float32); gy = np.zeros((H, W), np.float32)
    for dy in range(3):
        wx = [-1, 0, 1][dy]
        for dx in range(3):
            wy = [-1, 0, 1][dx]
            gx += wx * P[dy:dy+H, dx:dx+W]
            gy += wy * P[dy:dy+H, dx:dx+W]
    f_grad = np.minimum(1.0, np.sqrt(gx*gx + gy*gy) * 0.5)
    # 4) 垂直位置先验：图像下方通常是近处地面 -> 深度偏小
    yy = (np.arange(H, dtype=np.float32) + 0.5) / H
    f_vpos = np.broadcast_to(yy[:, None], (H, W)).astype(np.float32).copy()
    # 5) 径向位置：中心区域的物体通常更近（摄影构图先验）
    ys = (yy - 0.5) * 2
    xs = ((np.arange(W, dtype=np.float32) + 0.5) / W - 0.5) * 2
    r = np.sqrt(xs[None,:]**2 + ys[:,None]**2) / math.sqrt(2)
    f_radial = (1.0 - np.clip(r, 0, 1)).astype(np.float32)
    # 6) 平滑亮度（大尺度明暗，形状轮廓的粗略指示）
    f_smooth = mean3
    return np.stack([f_lum, f_contrast, f_grad, f_vpos, f_radial, f_smooth]).astype(np.float32)

# ---------------- 合成场景生成（带精确深度真值） ----------------
# 64x64 小图，前端上采样到 128 网格浮雕。场景模拟"近处物体 + 远处背景"。
N = 64

def gen_scene(idx):
    rng = np.random.RandomState(idx * 977 + 13)
    img = np.zeros((N, N, 3), np.float32)
    depth = np.zeros((N, N), np.float32)
    # 背景：渐变天空/墙面，整体偏冷、较远（深度大）
    t = np.linspace(0, 1, N, dtype=np.float32)[:, None]
    bg = 0.18 + 0.12 * t + rng.rand(N, 1)*0.03
    img[:] = np.stack([bg*0.8, bg*0.9, bg*1.15], axis=-1)
    depth[:] = 0.78 - 0.18*t  # 上远下近
    # 地面带（下部）：纹理 + 更近
    gy0 = int(rng.uniform(0.52, 0.68) * N)
    if gy0 < N:
        g = np.linspace(0, 1, N-gy0, dtype=np.float32)[:, None]
        ground = 0.22 + 0.18*(1-g) + rng.rand(N-gy0, N)*0.05
        img[gy0:] = np.stack([ground*1.05, ground*0.92, ground*0.8], axis=-1)
        depth[gy0:] = 0.55 - 0.18*(1-g[:,0])[:,None]
    # 放置 1-3 个近处物体（球/柱），带光照 -> 亮度梯度线索，中心更近
    n_obj = rng.randint(1, 4)
    for _ in range(n_obj):
        cx = rng.uniform(0.2, 0.8)*N; cy = rng.uniform(0.25, 0.72)*N
        r = rng.uniform(0.12, 0.26)*N
        yy, xx = np.mgrid[0:N, 0:N]
        dist = np.sqrt((xx-cx)**2 + (yy-cy)**2) / r
        mask = dist < 1.0
        if mask.sum() < 20: continue
        # 球面法线光照：左上亮、右下暗 -> f_grad/f_contrast 强
        nx = (xx-cx)/r; ny = (cy-yy)/r
        nz = np.sqrt(np.maximum(0, 1-nx**2-ny**2))
        light = np.clip(0.35 + 0.65*(nx*(-0.5)+ny*0.6+nz*0.7), 0, 1)
        albedo = rng.uniform(0.45, 0.9)
        shade = light*albedo
        hue = rng.uniform(0.6, 1.0)
        col = np.stack([shade*hue, shade*(0.85+0.15*hue), shade*(0.7+0.3*hue)], axis=-1)
        img[mask] = img[mask]*0.15 + col[mask]*0.85
        # 深度：球面中心最近（凸起），边缘过渡到背景深度
        obj_d = 0.12 + 0.30*(1-nz[mask])  # 中心 0.12，边缘 0.42
        depth[mask] = obj_d
    # 轻微噪声，避免网络死记
    img = np.clip(img + rng.randn(N, N, 1)*0.012, 0, 1)
    return img.astype(np.float32), depth.astype(np.float32)

# ---------------- 网络组件（从零手写前向 + 反向） ----------------
def im2col(x, k, pad=1):
    """x:(B,C,H,W) -> cols:(B,C*k*k,Ho*Wo)  用 sliding_window_view 零 Python 循环"""
    B,C,H,W = x.shape
    xp = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad))) if pad else x
    wins = sliding_window_view(xp, (k,k), axis=(2,3))   # (B,C,Ho,Wo,k,k)
    Ho, Wo = wins.shape[2], wins.shape[3]
    cols = wins.transpose(0,1,4,5,2,3).reshape(B, C*k*k, Ho*Wo)
    return np.ascontiguousarray(cols), (H, W, Ho, Wo)

def col2im(dcols, k, pad, shape):
    """dcols:(B,C*k*k,Ho*Wo) -> (B,C,H,W)"""
    B, Ck, HoWo = dcols.shape
    H, W, Ho, Wo = shape
    C = Ck // (k*k)
    d = dcols.reshape(B, C, k, k, Ho, Wo)
    xp = np.zeros((B, C, H+2*pad, W+2*pad), np.float32)
    for i in range(k):
        for j in range(k):
            xp[:,:,i:i+Ho, j:j+Wo] += d[:,:,i,j]
    return xp[:,:,pad:pad+H, pad:pad+W]

class ConvLayer:
    def __init__(self, ci, co, k=3, relu=True):
        scale = math.sqrt(2.0/(k*k*ci))
        self.W = (np.random.randn(co, ci, k, k)*scale).astype(np.float32)
        self.b = np.zeros(co, np.float32)
        self.k, self.relu = k, relu
    def forward(self, x):
        cols, shape = im2col(x, self.k)                     # (B,C*k*k,Ho*Wo)
        Wf = self.W.reshape(self.W.shape[0], -1)            # (CO,C*k*k)
        out = np.tensordot(cols, Wf, axes=([1],[1]))        # (B,Ho*Wo,CO)
        B,HoWo,CO = out.shape
        out = out.transpose(0,2,1).reshape(B,CO,shape[2],shape[3]) + self.b[:,None,None]
        self.cols, self.shape = cols, shape
        self.mask = (out>0).astype(np.float32) if self.relu else np.ones_like(out)
        return np.maximum(0,out) if self.relu else out
    def backward(self, dout, lr):
        d = dout*self.mask
        B,CO,Ho,Wo = d.shape
        dflat = d.transpose(0,2,3,1).reshape(B, Ho*Wo, CO)  # (B,Ho*Wo,CO)
        Wf = self.W.reshape(CO, -1)
        dWf = np.tensordot(dflat, self.cols, axes=([0,1],[0,2]))  # (CO,C*k*k)
        db = d.sum(axis=(0,2,3))
        dcols = np.tensordot(dflat, Wf, axes=([2],[0])).transpose(0,2,1)  # (B,C*k*k,Ho*Wo)
        dx = col2im(dcols, self.k, 1, self.shape)
        # dout 已按整个 batch 的元素数取平均，这里不能再除以 B（否则梯度缩小 B 倍，学不动）
        self.W -= lr*dWf.reshape(self.W.shape)
        self.b -= lr*db
        return dx

class Net:
    """轻量卷积自编码器：先在 32x32 上卷积（降计算量），再上采样回 64x64。
    Conv(6->16) -> Conv(16->16) -> UpSample2x -> Conv(16->8) -> Conv(8->1)->Sigmoid
    纯前馈无 skip，输入输出同尺寸，稠密回归。"""
    def __init__(self):
        self.c1 = ConvLayer(6, 16)       # 32x32
        self.c2 = ConvLayer(16, 16)      # 32x32
        self.c3 = ConvLayer(16, 8)       # 64x64 (上采样后)
        self.c4 = ConvLayer(8, 1, relu=False)
    def forward(self, x):
        # x: (B,6,64,64) -> 2x2 maxpool 到 32x32
        B,C,H,W = x.shape
        xl = x.reshape(B,C,H//2,2,W//2,2).max(axis=(3,5))
        self.xl_shape=(H//2,W//2)
        h1 = self.c1.forward(xl)         # (B,16,32,32)
        h2 = self.c2.forward(h1)         # (B,16,32,32)
        up = np.repeat(np.repeat(h2,2,axis=2),2,axis=3)  # (B,16,64,64)
        h3 = self.c3.forward(up)         # (B,8,64,64)
        out = self.c4.forward(h3)        # (B,1,64,64)
        self.out = 1/(1+np.exp(-np.clip(out,-20,20)))
        return self.out
    def backward(self, dout, lr):
        d = dout*self.out*(1-self.out)
        d = self.c4.backward(d, lr)
        d = self.c3.backward(d, lr)
        # upsample 反向：2x2 块求和回 32x32
        B,C,H,W = d.shape
        d_up = d.reshape(B,C,H//2,2,W//2,2).sum(axis=(3,5))
        d = self.c2.backward(d_up, lr)
        d = self.c1.backward(d, lr)
        return None

def main():
    # 数据集
    NCACHE = int(os.environ.get('DR_NCACHE', '240'))
    print("生成合成场景与线索特征...")
    Xs=[]; Ys=[]
    for i in range(NCACHE):
        img, dep = gen_scene(i)
        Xs.append(extract_features(img)); Ys.append(dep)
    X = np.stack(Xs); Y = np.stack(Ys)[:, None]  # (N,1,H,W)
    perm = np.random.permutation(NCACHE)
    split = int(NCACHE*0.85)
    tr, te = perm[:split], perm[split:]
    Xtr,Ytr,Xte,Yte = X[tr],Y[tr],X[te],Y[te]
    print(f"训练 {len(tr)} 测试 {len(te)}  特征shape={X.shape}")

    net = Net()
    lr = float(os.environ.get('DR_LR', '0.02'))
    epochs = int(os.environ.get('DR_EPOCHS', '30'))
    batch = 32
    hist=[]
    for ep in range(epochs):
        idx = np.random.permutation(len(tr))
        tot=0; nb=0
        for s in range(0, len(tr), batch):
            b = idx[s:s+batch]
            xb, yb = Xtr[b], Ytr[b]
            pred = net.forward(xb)
            # 回归损失 MSE + 梯度平滑正则
            mse = np.mean((pred-yb)**2)
            d = pred[:,:,:,1:]-pred[:,:,:,:-1]
            dd = pred[:,:,1:,:]-pred[:,:,:-1,:]
            tv = 0.005*(np.mean(d*d)+np.mean(dd*dd))
            loss = mse+tv
            # dL/dpred
            dp = 2*(pred-yb)/pred.size
            dp[:,:,:,1:] += 0.005*2*d/d.size
            dp[:,:,:,:-1] -= 0.005*2*d/d.size
            dp[:,:,1:,:] += 0.005*2*dd/dd.size
            dp[:,:,:-1,:] -= 0.005*2*dd/dd.size
            net.backward(dp, lr)
            tot+=loss; nb+=1
        # 测试
        pv=net.forward(Xte[:48]); mae=float(np.mean(np.abs(pv-Yte[:48])))
        hist.append({'ep':ep+1,'loss':round(float(tot/nb),5),'mae':round(mae,5)})
        if (ep+1)%10==0 or ep==0:
            print(f"epoch {ep+1:3d}  loss={tot/nb:.4f}  test_MAE={mae:.4f}")
    # 最终测试统计
    pv=net.forward(Xte); mae=float(np.mean(np.abs(pv-Yte))); mse=float(np.mean((pv-Yte)**2))
    corr=float(np.corrcoef(pv.ravel(),Yte.ravel())[0,1])
    print(f"最终: MAE={mae:.4f} MSE={mse:.4f} 相关系数={corr:.4f}")

    def flat(l): return {'W':np.array(l.W,np.float32).tolist(),'b':np.array(l.b,np.float32).tolist()}
    weights={'c1':flat(net.c1),'c2':flat(net.c2),'c3':flat(net.c3),'c4':flat(net.c4),
             'meta':{'mae':round(mae,4),'mse':round(mse,4),'corr':round(corr,4),'epochs':epochs,'N':N}}
    json.dump(weights, open(os.path.join(HERE,'weights.json'),'w'),separators=(',',':'))
    json.dump(hist, open(os.path.join(HERE,'history.json'),'w'))
    # 导出几个测试样本供 JS 一致性验证
    tvec=[]
    for k in range(8):
        f=Xte[k]; p=net.forward(f[None])[0,0]
        tvec.append({'feat':f.ravel().tolist(),'depth':p.ravel().tolist()})
    json.dump(tvec, open(os.path.join(HERE,'test_vectors.json'),'w'),separators=(',',':'))
    print("已导出 weights.json / history.json / test_vectors.json")

if __name__=='__main__':
    main()
