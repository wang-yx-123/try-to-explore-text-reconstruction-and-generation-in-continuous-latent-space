import json, collections
from pathlib import Path
root=Path(__file__).resolve().parent
p=root/'runs/flow_20261217'
def read(f):return [json.loads(x) for x in f.read_text(encoding='utf8').splitlines()]
def pairs(ids):
    out=[]
    for i in ids:
        if i in (0,1):break
        out.append(i)
    return list(zip(out,out[1:]))
report=r'''# VAE 隐空间的 Flow Matching 生成实验 · 2026-12-17

三个模型都改善了指定位置的结束标记预测，但生成样本仍以碎片为主，不能据此认定模型已学会生成连贯文本。下方链接保留全部样本，没有筛选或修复。

|语言及样本|训练句数|验证速度 MSE（初始 → 最终）|末位正确结束|含 � 的输出|空输出|训练集相邻 token 对覆盖率|真实测试集覆盖率|
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for lang,name,folder in [('zh','中文','zh_opus100'),('en','英语','en_opus100'),('fr','法语','fr_books')]:
    q=p/lang
    a=json.loads((q/'metrics.json').read_text()); rows=read(q/'samples.jsonl'); assert len(rows)==256
    ds=root.parent/'text_vqgan/data'/folder
    known={b for r in read(ds/'train.jsonl') for b in pairs(r['ids'])}
    def coverage(records):
        bs=[b for r in records for b in pairs(r['ids'])]; return f'{sum(b in known for b in bs)/len(bs):.1%}'
    def comp(field):return ' → '.join(str(a['stats'][k][field]) for k in ['raw','flow'])
    cov=' → '.join(coverage([r[k] for r in rows]) for k in ['raw','flow'])
    report+=f"|[{name}]({lang}/compare.md)|{a['train']}|{a['history'][0][2]:.4f} → {a['history'][-1][2]:.4f}|{comp('eos')}|{comp('bad')}|{comp('empty')}|{cov}|{coverage(read(ds/'test.jsonl'))}|\n"
    lines=[f'# {name}：256 组相同噪声与句长的对照','[返回报告](../report.md) · [原始数据](samples.jsonl) · [训练记录](metrics.json)','每组第一行是直接解码，第二行是流模型生成后解码。双引号内为原始文本，空字符串表示空输出。']
    for i,r in enumerate(rows,1):
        assert all(len(r[k]['ids'])==r['length'] for k in ['raw','flow'])
        lines.extend([f"## {i} · 目标长度 {r['length']}",'```text',*[json.dumps(r[k]['text'],ensure_ascii=False) for k in ['raw','flow']],'```'])
    (q/'compare.md').write_text('\n\n'.join(lines[:3])+'\n\n'+'\n'.join(lines[3:]),encoding='utf8')
    print(name,[r['flow']['text'] for r in rows[:3]])
report+=r'''
除验证损失外，箭头表示同一批噪声直接解码 → 经过流模型后解码。每种语言各 256 组。末位正确结束要求最后一个有效位置为 EOS，且此前没有 EOS 或 PAD。解码器在首个 EOS 或 PAD 处截断。含 � 指至少出现一个替换字符，不等同于全部语法错误。相邻对覆盖率统计截断前相邻 token 对在本语言训练集中出现过的比例，按出现次数加权，不含结束符；真实测试集仅作参照，未参与训练。该指标只衡量局部组合，不能衡量语义。

## 建模与复现

[训练脚本](../../flow_probe.py) 使用 2026-12-06 的三套 final.pt，冻结 VAE，核对原分词器和语料哈希。每种语言独立训练。编码器为每个位置给出 64 维对角高斯参数，训练时每次重新抽取整句后验样本。每句独立采一个时间，所有位置共享。噪声与目标独立配对。网络不接收目标文本。

$$
z_1=\mu(x)+\exp(\tfrac12\log\sigma^2(x))\odot\eta,\quad z_0,\eta\sim\mathcal N(0,I),\quad t\sim U[0,1],\quad z_t=(1-t)z_0+tz_1
$$

$$
\mathcal L=\mathbb E\left[\frac{1}{64L}\sum_{j=1}^{L}\left\|v_\theta(z_t,t,L)_j-(z_1-z_0)_j\right\|_2^2\right]
$$

每句的有效长度 L 包含 EOS，不包含 PAD。网络使用 3 层双向 Transformer，宽度 128，4 个头，前馈层宽度 384，共 538,048 个参数。网络接收绝对位置、时间及其正弦值、距末位距离和末位标志。AdamW 优化器使用峰值学习率 0.0005，预热 100 步后按余弦调度，batch 64，共 2,000 步。验证损失使用固定随机种子的 512 次有放回抽样，不是测试集生成分数。

生成阶段只从训练集抽取长度，不输入句子内容。模型从标准高斯噪声出发，用 50 步显式 Euler 法积分，再由原解码器逐位置取最大概率 token。因此模型学习的是给定长度的生成，末位标志直接提供了句尾位置。模型并未独立推断句长。训练种子 1217，生成种子 3017。每个语言子目录保存 velocity.pt、metrics.json 和 samples.jsonl。复跑时请先将脚本的 OUT 改为新目录。

## 解释与下一步

VAE 重建时，编码器已经从原文提取了每个位置的信息。随机生成时，速度场必须同时恢复单个位置的分布和跨位置的依赖。验证速度损失下降并不能保证后者。中文的替换字符与生成的字节片段无法组成合法字符相符，但本实验没有单独确定原因。下一步可固定句长，在几十句训练样本上测试模型能否过拟合，再比较后验均值和后验采样两种目标，区分拟合能力和后验噪声的影响。
'''
(p/'report.md').write_text(report,encoding='utf8'); print(report.split('除验证')[0])
