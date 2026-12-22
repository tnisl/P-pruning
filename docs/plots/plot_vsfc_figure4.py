"""Render three PNGs in the style of the paper's Figure 4.

Source: experiments/result.md, UIT-VSFC Figure 4 section.
Pruning times are converted from seconds to minutes for the log time axis.
The KCM point at 0.2 is the head extension documented in result.md.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/presentation/assets'
OUT.mkdir(exist_ok=True)
source = (ROOT / 'experiments/result.md').read_text(encoding='utf-8')
section = source.split('## UIT-VSFC Sentiment - Figure 4', 1)[1]

def table(text):
    rows = [[v.strip() for v in line.strip().strip('|').split('|')]
            for line in text.splitlines() if line.startswith('|')]
    return [dict(zip(rows[0], row)) for row in rows[2:]]

fine = table(section.split('### Hình phải:', 1)[1].split('### Hình trái:', 1)[0])
prune = table(section.split('### Hình trái:', 1)[1])

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.titlesize': 15, 'axes.labelsize': 13,
    'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 1.0, 'legend.fontsize': 11,
    'savefig.dpi': 300,
})

def canvas():
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    fig.subplots_adjust(left=.16, bottom=.17, right=.96, top=.87)
    ax.set_axisbelow(True)
    return fig, ax

styles = [('Mask Tuning', 'Mask-Tuning', '#77828f', 's'),
          ('KCM', 'KCM', '#4282bd', '*'),
          ('Ours', 'Ours', '#e51c42', 'x')]
for ratio in (0.6, 0.2):
    fig, ax = canvas()
    selected = [r for r in prune if float(r['FLOPs mục tiêu']) == ratio]
    for key, label, color, marker in styles:
        row = next(r for r in selected if r['Phương pháp'].startswith(key))
        ax.scatter(float(row['Pruning (giây)']) / 60,
                   float(row['Accuracy Test (%)']), marker=marker, color=color,
                   s=90 if marker == '*' else 65, linewidths=1.6, label=label,
                   zorder=4)
    ax.set_xscale('log')
    ax.set(xlim=(.08, 4), ylim=(0, 100), ylabel='Accuracy',
           xlabel='Time costs (mins)', title=f'Pruning Time (FLOPs = {ratio:.1f})')
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.grid(which='major', color='#b8b8b8', linewidth=.8)
    ax.grid(which='minor', axis='x', color='#dedede', linewidth=.6)
    ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=.95)
    path = OUT / f'uit-vsfc-figure4-left-{ratio:.1f}.png'
    fig.savefig(path, facecolor='white')
    plt.close(fig)
    print(path.name)

fig, ax = canvas()
rows = sorted((r for r in fine if r['Phương pháp'] == 'Ours'),
              key=lambda r: float(r['FLOPs mục tiêu']), reverse=True)
x = [float(r['FLOPs mục tiêu']) for r in rows]
y = [float(r['Speedup'].removesuffix('x')) for r in rows]
ax.axhline(1, color='black', linestyle='--', linewidth=1.3, label='PhoBERT-base-v2')
ax.plot(x, y, color='#e51c42', marker='x', markersize=7, linewidth=1.6,
        markeredgewidth=1.5, label='Ours')
ax.set(xlim=(.92,.18), ylim=(.85, 2.1), xlabel='Relative FLOPs',
       ylabel='Speed up (x)', title='Fine-tuning Time')
ax.set_xticks([.9,.8,.7,.6,.5,.4,.3,.2])
ax.set_yticks([1,1.2,1.4,1.6,1.8,2])
ax.grid(color='#b8b8b8', linewidth=.8)
ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=.95)
path = OUT / 'uit-vsfc-figure4-right.png'
fig.savefig(path, facecolor='white')
plt.close(fig)
print(path.name)
