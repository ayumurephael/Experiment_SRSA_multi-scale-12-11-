"""Unlabelled measurement of actual frozen model and complete prefix pipeline sensitivity."""
import hashlib
import json
from pathlib import Path
import sys
import torch
import numpy as np
from scipy.stats import spearmanr
from publish import HERE,grid,link
from predict_reference import FACTORS,predict_multiview,scores,normal_score
sys.path.insert(0,str(HERE.parent/"2026-12-05-fast-production/SRSA"))
from shifted_attention.evaluation.inference import Predictor

def infer(model,x,k):
    s,_=predict_multiview(model,x,k,resolutions=FACTORS,smoothing=1,evidence="none")
    f=normal_score(s)+normal_score(scores(x,k)["ensemble"])
    return s,f

def main():
    torch.set_num_threads(2)
    path=HERE.parent/"2026-12-06-srsa-tsbad-contribution/weights/srsa-256-step16000.pt"
    cp=hashlib.sha256(path.read_bytes()).hexdigest()
    assert cp=="7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"
    model=Predictor(path,"cpu")
    rows=[];records=[]
    for c in (2,5):
        rng=np.random.default_rng(81+c);n=705;k=301;t=np.arange(n)
        x=(.3*rng.normal(size=(n,c))+np.sin(t[:,None]/np.arange(4,4+c))+np.cos(t[:,None]/37)).astype("f4")
        u=(2.**np.arange(1,c+1)).astype("f4");perm=np.arange(c-1,-1,-1)
        weak=x.copy();weak[:,0]*=1.e-4
        specs=[("反转通道顺序",x,k,x[:,perm],k,1),("各通道不同单位倍率与零点",x,k,x*u+np.arange(c,dtype="f4"),k,1),
               ("低 IQR 通道单独放大 65536 倍",weak,k,weak*np.r_[65536.,np.ones(c-1)].astype("f4"),k,1),
               ("重复第一个传感器列",x,k,np.column_stack((x,x[:,0])).astype("f4"),k,1),
               ("移除最后一个传感器",x,k,x[:,:-1],k,1),
               ("采样加倍，每点重复两次",x,k,np.repeat(x,2,axis=0),2*k,2),
               ("末尾追加 151 个新工况观测",x,k,np.concatenate([x,(4+rng.normal(size=(151,c))).astype("f4")]),k,1)]
        base=infer(model,x,k)
        for label,orig,cut,alt,k2,stride in specs:
            a=base if orig is x else infer(model,orig,cut)
            b=infer(model,alt,k2)
            out=[]
            for p,q in zip(a,b):
                q=q[::stride][:n];out += [float(spearmanr(p,q).statistic),float(np.max(abs(p-q)))]
            rec=dict(channels=c,transform=label,model_rho=out[0],model_max=out[1],combined_rho=out[2],combined_max=out[3])
            records.append(rec);rows.append([str(c),label,*[f"{v:.5g}" for v in out]])
    (HERE/"model-transform-check.json").write_text(json.dumps(dict(weights=cp,device="cpu",precision="float32",records=records),ensure_ascii=False,indent=2),encoding="utf8")
    text='<section><h2>用真实 16k 权重核验输入条件</h2><p>在 705 个原始时点、2 和 5 个通道的两条合成观测上，分别复算六尺度神经分数及其与指定前缀近邻的完整融合。前 301 点用于校准，每次只改一种条件；两倍采样相应将前缀长度也加倍。比较同一原始时点的排序与逐点差值，全程没有事件标签。神经输出为概率，融合输出为两个高斯秩分数之和，两列差值的单位不同。</p>'
    text+=grid(["通道","受控变换","模型秩相关","模型最大绝对差","融合秩相关","融合最大绝对差"],rows)
    text+='<p>普通量纲下中位数/IQR 会抵消正比例换算；当换算跨过 IQR=0.001 的保护分支，这个推论不再成立。重复采样会改变模型实际观察的物理时长，离线模型和全段排序也可随新观测而改写先前分数。测试给出两组数值输入上的实测范围；更多源、精度、更大通道数仍需分别确认。'+link("check_model_transforms.py","冻结权重变换试验")+' · '+link("model-transform-check.json","未取整的逐项变化")+'。</p></section>'
    (HERE/"model-transforms.html").write_text(text,encoding="utf8")
if __name__=="__main__":main()
