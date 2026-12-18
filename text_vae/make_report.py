from __future__ import annotations

import argparse
import base64
import json
import math
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image

LANGUAGES = {'zh': '中文', 'en': '英语', 'fr': '法语'}
DATA_NAMES = {'zh': 'OPUS-100 en–zh（中文侧）', 'en': 'OPUS-100 en–zh（英文侧）', 'fr': 'OPUS Books en–fr（法文侧）'}
VARIANCE_NAMES = {
    'aggregate_mean': '聚合均值',
    'expected_conditional_variance': '平均条件方差',
    'variance_of_conditional_mean': '条件均值的方差',
    'aggregate_variance': '聚合方差',
}
REPORT_NAME = '中英法_VAE文本重建实验报告_2026-12-06.html'
FIGURE_NAME = '高斯隐空间方差分解_测试集.png'

CSS = '''
:root { color-scheme: light; background: #f0f3f6; color: #182636; }
body { margin: 0; font: 17px/1.65 "Times New Roman", "SimSun", serif; }
main { box-sizing: border-box; max-width: 1110px; margin: 0 auto; padding: 42px 50px 54px;
       background: white; border-top: 5px solid #245f65; }
header { padding-bottom: 22px; border-bottom: 1px solid #d9e1e8; }
header p { margin: 8px 0 0; color: #435465; }
h1, h2, h3 { line-height: 1.3; margin: 0; }
h1 { font-size: clamp(29px, 4vw, 41px); }
h2 { margin: 32px 0 12px; font-size: 25px; }
h3 { font-size: 18px; margin: 16px 0 7px; }
p, ul { margin: 9px 0; }
nav { display: flex; flex-wrap: wrap; gap: 6px 22px; margin-top: 12px; }
a { color: #075c65; text-underline-offset: 3px; }
section { scroll-margin-top: 16px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.table-scroll { overflow-x: auto; margin: 12px 0; }
th, td { padding: 7px 10px; border-bottom: 1px solid #dce4e8; text-align: left; vertical-align: top; }
thead th { background: #edf4f5; }
td.num { text-align: right; white-space: nowrap; }
tbody tr.primary { background: #f2f8f8; }
tbody tr.group-start > * { border-top: 1.5px solid #9cacb9; }
.figure { margin: 18px 0; }
.figure img { display: block; width: 100%; height: auto; }
figcaption, .note { color: #435465; font-size: .94em; }
.equation { margin: 10px 0; }
.equation img { display: block; max-width: 100%; height: auto; }
.samples { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 22px; }
.sample { border-top: 1px solid #c4d3dc; padding-bottom: 6px; }
.sample dl { display: grid; grid-template-columns: 6em 1fr; margin: 0; gap: 6px 10px; }
.sample dt { font-weight: bold; }
.sample dd { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
details { border-top: 1px solid #dce4e8; padding-top: 9px; margin: 9px 0; }
summary, caption { font-weight: bold; text-align: left; }
caption { padding: 0 0 6px; }
code, pre { font: inherit; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f3f6f8; padding: 12px; line-height: 1.5; }
@media (max-width: 700px) {
  main { padding: 26px 18px 42px; }
  .samples { grid-template-columns: 1fr; }
}
'''


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def pct(value: float) -> str:
    return f'{value:.2%}'


def number(value) -> str:
    return f'<td class="num">{value}</td>'


def table(headers: tuple[str, ...], rows: list[str], caption: str = '') -> str:
    columns = ''.join(f'<th scope="col">{header}</th>' for header in headers)
    caption_html = f'<caption>{caption}</caption>' if caption else ''
    return f'<div class="table-scroll"><table>{caption_html}<thead><tr>{columns}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def image_data(content: bytes) -> str:
    return 'data:image/png;base64,' + base64.b64encode(content).decode('ascii')


def equation(latex: str, alt: str) -> str:
    output = BytesIO()
    math_to_image(f'${latex}$', output, dpi=216, format='png', color='#182636')
    data = output.getvalue()
    width = int.from_bytes(data[16:20], 'big') / 2.25
    return f'<div class="equation"><img src="{image_data(data)}" width="{width:.0f}" alt="{escape(alt)}"></div>'


def variance_figure(path: Path, posteriors: dict):
    colors = ('#21658a', '#9b4634', '#22736a')
    keys = ('expected_conditional_variance', 'variance_of_conditional_mean', 'aggregate_variance')
    styles = ('--', ':', '-')
    values = [p['test']['coordinates_1_to_64'] for p in posteriors.values()]
    upper = max(1.1, math.ceil(10 * max(max(v['aggregate_variance']) for v in values)) / 10)
    with plt.rc_context({'font.family': ['Times New Roman', 'SimSun'], 'font.size': 12,
                         'axes.unicode_minus': False}):
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10.1, 3.22), dpi=175)
        for axis, language, coordinates in zip(axes, LANGUAGES, values, strict=True):
            axis.set_title(LANGUAGES[language], pad=8)
            for key, color, style in zip(keys, colors, styles, strict=True):
                axis.plot(range(1, 65), coordinates[key], label=VARIANCE_NAMES[key],
                          color=color, linestyle=style, linewidth=1.65)
            axis.set(xlim=(1, 64), ylim=(0, upper * 1.025), xticks=(1, 16, 32, 48, 64))
            axis.set_axisbelow(True)
            axis.grid(axis='y', color='#dce4e8', linewidth=.7)
            axis.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('方差')
        lines, labels = axes[0].get_legend_handles_labels()
        fig.legend(lines, labels, ncols=3, loc='upper center', frameon=False)
        fig.supxlabel('潜变量维度（1–64）', fontsize=12, y=.025)
        fig.subplots_adjust(left=.07, right=.985, bottom=.19, top=.76, wspace=.19)
        with path.open('xb') as output:
            fig.savefig(output, format='png', facecolor='white')
        plt.close(fig)


def reconstruction_table(scores: dict) -> str:
    rows = []
    for language, result in scores.items():
        current = result['reconstructions']
        historical = result['historical']
        models = [('VAE 后验均值', current['posterior_mean']),
                  ('VAE 后验采样（8 次平均）', current['posterior_sample_average']),
                  ('历史 VQ 续训对照', historical['vq']), ('历史 VQ-GAN', historical['vq_gan'])]
        for i, (model, metrics) in enumerate(models):
            denominator = metrics['sentence_evaluations'] if i == 1 else metrics['sentences']
            exact = f'{metrics["exact_sentences"]:,} / {denominator:,}（{pct(metrics["exact_match"])}）'
            css_class = 'group-start primary' if i == 0 else 'primary' if i == 1 else ''
            lang_cell = f'<th scope="rowgroup" rowspan="4">{LANGUAGES[language]}</th>' if i == 0 else ''
            rows.append(f'<tr class="{css_class}">{lang_cell}<th scope="row">{model}</th>'
                        + number(pct(metrics['token_accuracy'])) + number(exact)
                        + number(pct(metrics['character_error_rate'])) + '</tr>')
    return table(('语言', '模型与解码方式', 'Token 准确率', '整句精确匹配', '字符错误率'), rows)


def example_cards(run: Path) -> str:
    blocks = []
    for language, label in LANGUAGES.items():
        path = run / language / 'evaluation' / 'reconstructions.jsonl'
        records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        first_error = next((row for row in records if row['posterior_draws'][0]['character_edits'] > 0), None)
        chosen = [records[0]]
        if first_error and first_error != records[0]:
            chosen.append(first_error)
        for item in chosen:
            entries = [('原文', item['original']), ('VAE 均值', item['posterior_mean']['text']),
                       ('VAE 第一次采样', item['posterior_draws'][0]['text']), ('历史 VQ-GAN', item['vq_gan']['text'])]
            texts = ''.join(f'<dt>{name}</dt><dd lang="{language}">{escape(text)}</dd>' for name, text in entries)
            blocks.append(f'<article class="sample"><h3>{label}测试第 {item["test_index_1_based"]:,} 句</h3>'
                          f'<p class="note">样本 {escape(item["source_id"])} · {item["input_tokens_including_eos"]} 个 token（含 EOS）</p>'
                          f'<dl>{texts}</dl></article>')
    return '<div class="samples">' + '\n'.join(blocks) + '</div>'


def posterior_tables(posteriors: dict) -> tuple[str, str]:
    rows, details = [], []
    for language, posterior in posteriors.items():
        for split, name in (('test', '测试集'), ('train', '训练集')):
            result = posterior[split]
            summary = result['coordinate_summary']
            mean = summary['aggregate_mean']
            values = [f'{summary[key]["average"]:.5f}' for key in tuple(VARIANCE_NAMES)[1:]]
            rows.append(f'<tr><th scope="row">{LANGUAGES[language]}{name}</th>'
                        + number(f'{result["valid_slots_including_eos"]:,}')
                        + number(f'{mean["average"]:+.5f}<br>[{mean["min"]:+.4f}, {mean["max"]:+.4f}]')
                        + ''.join(number(value) for value in values)
                        + number(f'{result["mean_kl_to_standard_normal_nats_per_slot"]:.3f}') + '</tr>')
            moments = result['coordinates_1_to_64']
            detail_rows = [f'<tr><th scope="row">{index}</th>'
                           + ''.join(number(f'{value:.7f}') for value in values_at_coordinate) + '</tr>'
                           for index, values_at_coordinate in enumerate(zip(*moments.values(), strict=True), 1)]
            details.append(f'<details><summary>{LANGUAGES[language]}{name}的 64 维统计</summary>'
                           + table(('维度', *VARIANCE_NAMES.values()), detail_rows) + '</details>')
    overview = table(('集合', '潜变量位置数', '均值的维均值与范围', '平均条件方差', '条件均值方差的维均值',
                      '平均聚合方差', 'KL（nats/位置）'), rows)
    return overview, ''.join(details)


def data_table(runs: dict, summaries: dict) -> str:
    rows = []
    for lang, run in runs.items():
        counts = run['data']['counts']
        rows.append(f'<tr><th scope="row">{LANGUAGES[lang]}</th><td>{DATA_NAMES[lang]}</td>'
                    + number(f'{counts["train"]:,}') + number(f'{run["data"]["tokens_including_eos"]["train"]:,}')
                    + number(f'{counts["validation"]:,}') + number(f'{counts["test"]:,}')
                    + number(f'{summaries[lang]["completed_updates"]:,}')
                    + number(f'{summaries[lang]["elapsed_seconds"]:.1f} s') + '</tr>')
    return table(('语言', '来源', '训练句', '训练 token（含 EOS）', '验证句', '测试句', '更新步', '训练耗时'), rows)


def main():
    parser = argparse.ArgumentParser(description='Render the verified multilingual VAE run as an offline HTML report.')
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    runs = {lang: load(run / lang / 'run.json') for lang in LANGUAGES}
    summaries = {lang: load(run / lang / 'summary.json') for lang in LANGUAGES}
    scores = {lang: load(run / lang / 'evaluation' / 'metrics.json') for lang in LANGUAGES}
    posterior = {lang: load(run / lang / 'evaluation' / 'posterior_statistics.json') for lang in LANGUAGES}
    final = run / REPORT_NAME
    figure_path = run / FIGURE_NAME
    if final.exists() or figure_path.exists():
        raise FileExistsError('Use a new output directory or move the existing rendered report first.')
    counts = runs['zh']['parameters']
    phase_starts = '、'.join(f'{label}第 {summaries[lang]["stage1_best_step"]:,} 步'
                           for lang, label in LANGUAGES.items())
    ranges = '、'.join(f'{LANGUAGES[lang]} {pct(lo)}–{pct(hi)}' for lang, score in scores.items()
                      for lo, hi in [score['reconstructions']['posterior_sample_average']['per_draw_range']['exact_match']])
    ranges = f'<p>8 次采样各自的整句匹配率范围为{ranges}。每次采样均覆盖对应语言的全部测试句。</p>'
    posterior_equation = equation(
        r'q_\phi(z_t\mid x)=\mathcal{N}(\mu_t,\mathrm{diag}(\sigma_t^2)),\quad '
        r'z_t=\mu_t+\sigma_t\odot\varepsilon,\quad \varepsilon\sim\mathcal{N}(0,I)',
        '给定输入和 token 位置，后验为均值 μ、对角方差 σ² 的高斯分布。训练通过标准高斯噪声重参数化采样。')
    loss_equation = equation(r'\mathcal{L}=\mathrm{CE}_{\mathrm{token}}+\beta\,\mathrm{KL}_{\mathrm{slot}}',
                             '训练损失为平均 token 交叉熵加上 β 乘以平均位置 KL。')
    aggregate_equation = equation(
        r'm_j=\mathbb{E}_t[\mu_{t,j}],\qquad v_j=\mathbb{E}_t[\sigma^2_{t,j}]+'
        r'\mathrm{Var}_t(\mu_{t,j})',
        '第 j 维的聚合均值是条件均值的期望，聚合方差是平均条件方差与条件均值方差之和。')
    overview, details = posterior_tables(posterior)
    variance_figure(figure_path, posterior)
    variance_image = image_data(figure_path.read_bytes())
    local_files = []
    for lang, label in LANGUAGES.items():
        local_files.append(f'<li>{label} · <a href="{lang}/evaluation/reconstructions.jsonl">逐句对照</a> · '
                           f'<a href="{lang}/evaluation/metrics.json">评估指标</a> · '
                           f'<a href="{lang}/evaluation/posterior_statistics.json">完整高斯统计</a> · '
                           f'<a href="{lang}/run.json">训练配置与数据哈希</a> · '
                           f'<a href="{lang}/history.jsonl">训练日志</a> · <a href="{lang}/final.pt">权重</a></li>')
    html = f'''<!doctype html>
<html lang="zh-Hans">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>中英法 VAE 文本重建实验</title><style>{CSS}</style></head>
<body><main>
<header><h1>中英法 VAE 文本重建实验</h1><p>2026 年 12 月 6 日 · 逐语言训练 · {runs['zh']['gpu']}</p>
<nav aria-label="目录"><a href="#results">重建指标</a><a href="#examples">逐句对照</a><a href="#training">数据与训练</a><a href="#posterior">高斯隐空间</a><a href="#files">复现文件</a></nav></header>
<section id="results"><h2>测试集重建指标</h2>
{reconstruction_table(scores)}
<p>Token 准确率按非填充位置计算，含 EOS。模型逐位置选择得分最高的 token，文本在第一个 EOS 或 PAD 处截断。字符错误率为字符编辑次数总和除以原文字符总数。采样行的分母计入每句的 8 次重建。</p>
{ranges}
<p>本次对照固定了各语言的分词器、测试句、Transformer 主干配置、批量和自编码器更新步数。VAE、VQ 和 VQ-GAN 的中间表示容量与训练目标各异，表中的差距对应各自的完整配置。每种语言各训练一个随机种子。</p></section>
<section id="examples"><h2>原文与重建文本</h2>
<p>各语言展示测试集第 1 句和第一次采样重建中最早出现错误的句子。每句的 8 个采样结果均保存在逐句对照文件中。</p>
{example_cards(run)}</section>
<section id="training"><h2>数据、训练与模型</h2>
{data_table(runs, summaries)}
<p>每种语言沿用原实验对应的 1,024 词表字节级 BPE 分词器和数据划分，分词器及三份划分文件的 SHA-256 均与历史记录一致。输入最多 64 个 token，含 EOS。模型从头独立训练，种子为 42，批量为 32，每步更新一次，训练按阶段有放回抽取句子。</p>
<p>第一阶段训练 2,400 步，峰值学习率 0.0006，预热 50 步。第二阶段使用第一阶段的验证优选权重，起始检查点为{phase_starts}。第二阶段重新初始化 AdamW，训练 800 步，峰值学习率 0.0002，预热 20 步。各阶段在预热时开始余弦衰减，末端学习率为峰值的 20%。第一阶段使用原实验同样的前 256 条验证句，用两个固定采样种子求平均验证交叉熵。最终评估采用第 3,200 步权重。</p>
{table(('模块', '可训练参数', '结构'), [
    f'<tr><th scope="row">编码器</th>{number(format(counts["encoder"], ","))}<td>128 维 token 嵌入与可学习位置嵌入 → 2 层双向 Transformer → 两个独立的 128 → 64 线性层输出均值与对数方差</td></tr>',
    f'<tr><th scope="row">解码器</th>{number(format(counts["decoder"], ","))}<td>64 → 128 线性投影与独立位置嵌入 → 2 层双向 Transformer 并行解码 → 128 → 1,024 词表分类头</td></tr>',
    f'<tr><th scope="row">合计</th>{number(format(counts["total"], ","))}<td>每个 Transformer 块使用 4 个注意力头、512 维 GELU 前馈层、Pre-LN 和 0.1 dropout</td></tr>',
])}
<p>编码器为每个有效 token 位置输出一个依赖整句上下文的 64 维对角高斯。解码器以潜变量、位置嵌入和输入的有效长度掩码为输入。</p>
{posterior_equation}
{loss_equation}
<p>交叉熵按非填充 token 平均。KL 项对每个位置的 64 个维度求和，再对有效位置平均，先验固定为标准正态。KL 权重在前 800 步线性增加至 0.02，后续维持该值。训练使用 FP32、AdamW（动量系数 0.9 和 0.95、权重衰减 0.01）和 1.0 梯度范数裁剪。</p></section>
<section id="posterior"><h2>最终高斯隐空间</h2>
<p>每个 token 位置各有一组条件均值和方差。下面的统计给有效位置等权，包含 EOS，排除 PAD。位置条件高斯的集合构成混合分布，表中给出该混合分布各维的边缘矩。先验的每维均值为 0，方差为 1。</p>
{aggregate_equation}
{overview}
<figure class="figure"><img src="{variance_image}" alt="中文、英语、法语测试集的 64 个潜变量维度的聚合方差及其两个组成项。"><figcaption>测试集上各维的聚合方差分解。图中各维按模型坐标顺序排列。</figcaption></figure>
{details}
<p>完整高斯统计文件同时保存每个划分第 1 句第 1 个 token 的条件均值和方差向量。</p></section>
<section id="files"><h2>复现文件</h2><ul>{''.join(local_files)}</ul>
<p>从 <code>text_vae</code> 目录运行以下 PowerShell 命令可生成独立的复现实验。训练脚本读取同级 <code>text_vqgan</code> 的环境、分词器及数据文件，评估脚本也读取历史 VQ 与 GAN 测试输出。</p>
<pre>$python = '..\\text_vqgan\\.venv\\Scripts\\python.exe'
&amp; $python .\\train_vae.py --output .\\runs\\replication
&amp; $python .\\eval_vae.py --run .\\runs\\replication
&amp; $python .\\make_report.py --run .\\runs\\replication</pre>
<p class="note">重参数化方法参考 Kingma 与 Welling 的 <cite>Auto-Encoding Variational Bayes</cite>（arXiv:1312.6114）。</p></section>
</main></body></html>'''
    with final.open('x', encoding='utf-8') as output:
        output.write(html)
    print(final)


if __name__ == '__main__':
    main()
