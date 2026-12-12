"""Render the registered input-view experiment, with promotion and acceptance separate."""
from html import escape
import json
from pathlib import Path
from archive_summary import table

HERE=Path(__file__).resolve().parent
OUT=HERE/"model-eval"
LINK="../2026-12-11-srsa-vuspr/"


def main():
    lock=json.loads((OUT/"selection.json").read_bytes())
    chosen=lock["chosen"]
    dev=lock["dev"]
    files=sorted((OUT/"dev").glob("*.json"))
    assert len(files)==12
    official=None
    if lock["advance"] and (OUT/"evaluation.json").exists():
        official=json.loads((OUT/"evaluation.json").read_bytes());assert official["count"]==180
    out=['<section id="registered-input-views"><h2>《实验2》输入视图的冻结权重实测</h2>',
         '<p>本节复核能获得参考前缀边界的离线协议。12 个开发文件与正式 180 文件经观测矩阵内容去重后无交集。所有序列共用 16k 权重，原始值、三种等长移动均值、一阶及二阶差分、五种降采样分别进入模型。模型输入和分数校准只用观测与参考边界。前缀可以含异常，这种推理设定的适用条件是可以事先给出同类参考区间。</p>',
         '<ol><li>移动均值的宽度取 2、8、32，步长 1，包含当前点及其左侧历史，开头的实际分母为已到达点数，长度不变。一阶差分以 0 开头，二阶差分再对一阶结果同样处理。降采样输入为块均值，倍率取 2、4、8、16、32，不足一个块的尾部按实际长度取平均。</li>',
         '<li>每个视图单独在该视图的前缀上估计中位数与 IQR，沿用 SRSA 尺度下限和 [−30,30] 裁剪。降采样视图的参考统计只包含前缀内的值，包括前缀末尾的部分块。各视图在自己的时间轴上按 2048/512 滑窗、末窗贴齐，重叠 logits 平均。降采样结果按实际块中心线性插回原时间轴，端点保持最近值。</li>',
         '<li>令每个对齐后视图的 z 为 (logit−前缀均值)/前缀总体标准差，常量前缀的分母取 1。候选按 z₀＋λ maxᵥ zᵥ 融合，所有时间点都用同一组视图与 λ。每组 λ∈{0.25,0.5,1}。输出的整窗 logits 可以含后续点信息，整个过程适用于离线评分。</li>',
         '<li>固定四组为“3 种等长均值＋2 种差分”、“2/8/32 倍下采样＋2 种差分”、“2/4/8/16/32 倍下采样”和“10 种视图全用”。另测原始加五个降采样尺度的未做分数校准的等权 logit 平均。方法选择只比较开发集 13 个多视图候选，单视图用于核对各分量。开发集宏均必须超过旧双尺度对照才进入 Eva 180。</li></ol>',
         table(['开发集 12 文件','VUS-PR ↑'],[
             ['原始 SRSA',f'{dev["native"]*100:.4f}'],['历史双尺度（原始＋8 倍）',f'{lock["control"]*100:.4f}'],
             ['单独输入等长 8 点移动均值',f'{dev["avg8"]*100:.4f}'],
             ['原始＋等长均值及双差分，λ＝1',f'{dev["rolling_diff@1.0"]*100:.4f}'],
             ['原始＋所有十个视图的最大标准化 logit，λ＝1',f'{dev["complement@1.0"]*100:.4f}'],
             [f'冻结候选 {chosen}',f'{dev[chosen]*100:.4f}']]),
         '<p>等长移动平均保留时间步数，可以与原始逐点分数直接对齐。两种差分单独输入时，开发 VUS-PR 分别为 '+f'{100*dev["d1"]:.2f}% 和 {100*dev["d2"]:.2f}%'+ '；这种变换抑制稳定的平台段，只保留变化，使高阶差分难以独立表达持续状态。这里实际观察到单视图得分下降；其原因仍是待单独检验的解释。十视图融合在同批开发数据上相对原始输入提高 '+f'{100*(dev["complement@1.0"]-dev["native"]):.2f}'+' 个百分点。历史双尺度覆盖了更大的开发收益。</p>']
    if not lock["advance"]:
        out.append('<p>最优候选未跨过预先规定的开发集晋级线，本组未启动正式 180 文件复测。</p>')
    elif official is None:
        out.append('<p>该候选已按开发集规则固定，正式 180 文件成绩待完整计算。</p>')
    else:
        m=official["means"];dual=official["control"]
        out.append(table(['正式 180 文件','VUS-PR ↑','相对历史双尺度 ↑（百分点）'],[
            ['原始 SRSA',f'{m["native"]*100:.4f}',f'{(m["native"]-dual)*100:+.4f}'],
            ['历史双尺度',f'{dual*100:.4f}','0.0000'],
            [chosen,f'{m[chosen]*100:.4f}',f'{(m[chosen]-dual)*100:+.4f}']]))
        if m[chosen]<=dual:
            out.append('<p>开发集的额外收益未转移到完整正式集。有效提升表沿用已验证的配置。</p>')
    out.extend(['<p>同批实验使用两台 A100 上相同的 PyTorch 2.2.1、CUDA 12.1、cuDNN 8.9.2 与 BF16 模型乘法。GHL、CATSv2 两个真实窗口的前 512 个输出逐点一致。TAO 的 10,000 点移动平均视图和 OPPORTUNITY 的 248 通道池化视图均逐点比较原版与加速检测头，两机完整输出哈希一致。正式集原始分数来自训练作业的 float64 输出，计分时另行验证检查点与原始 CSV 的 SHA-256。</p>',
                f'<p><a href="{LINK}score_model_views.py">选择与计分脚本</a> · <a href="{LINK}model_views.py">模型视图实现</a> · <a href="{LINK}assist_model_views.py">经过逐点校验的批推理</a> · '
                f'<a href="{LINK}assist-logits/full-view-parity-hashes-2226.json">节点一数值回执</a> · <a href="{LINK}assist-logits/full-view-parity-hashes-2227.json">节点二数值回执</a> · '
                f'<a href="{LINK}model-eval/selection.json">12 条开发序列的全候选均值与锁定配置</a> · <a href="{LINK}protocol.json">预先固定的协议</a>。</p></section>'])
    (HERE/"model_view_section.html").write_text("\n".join(out),encoding="utf8")


if __name__=="__main__":main()
