/* 验证：浏览器 JS 推理 vs Python 训练结果 完全一致（逐像素对比） */
const fs = require('fs');
const path = require('path');
global.window = global;                       // depth_infer.js 挂在 window 上
require('./model_depth.js');                  // window.DEPTH_MODEL
require('./depth_infer.js');                  // window.DepthInfer

const vectors = JSON.parse(fs.readFileSync(path.join(__dirname, 'train', 'test_vectors.json'), 'utf8'));
let maxDiff = 0, sum = 0, count = 0, worst = -1;
vectors.forEach((s, k) => {
  const out = window.DepthInfer.predict(Float32Array.from(s.feat));
  for (let i = 0; i < out.length; i++) {
    const d = Math.abs(out[i] - s.depth[i]);
    if (d > maxDiff) { maxDiff = d; worst = k; }
    sum += d; count++;
  }
});
console.log(`样本 ${vectors.length}  像素 ${count}  平均误差 ${(sum / count).toExponential(3)}  最大误差 ${maxDiff.toExponential(3)} (样本 ${worst})`);
if (maxDiff > 1e-4) {
  console.error('❌ JS/Python 推理不一致，请检查权重导出顺序或卷积实现');
  process.exit(1);
}
console.log('✅ JS 与 Python 推理一致（误差 < 1e-4）');
