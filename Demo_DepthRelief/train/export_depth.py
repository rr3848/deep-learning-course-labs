# -*- coding: utf-8 -*-
"""导出训练好的深度模型为浏览器 JS 文件（展平权重，避免 fetch/CORS）"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
w = json.load(open(os.path.join(HERE,'weights.json'), encoding='utf-8'))
h = json.load(open(os.path.join(HERE,'history.json'), encoding='utf-8'))

def flat4(a):
    # a: (CO,CI,k,k) -> 一维，索引 ((co*CI+ci)*k+ky)*k+kx
    return [v for co in a for ci in co for row in ci for v in row]

layers={}
for name in ['c1','c2','c3','c4']:
    layers[name]={'W':flat4(w[name]['W']),'b':w[name]['b']}
payload={
    'meta':w['meta'],
    'layers':layers,
    'history':h
}
out='window.DEPTH_MODEL='+json.dumps(payload,separators=(',',':'))+';'
target=os.path.join(os.path.dirname(HERE),'model_depth.js')
open(target,'w',encoding='utf-8').write(out)
print('已导出', target, round(len(out)/1024,1),'KB')
