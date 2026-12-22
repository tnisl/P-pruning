"""Compare UVW test perplexity and VlogQA test F1, using recorded results.

UVW KCM 50% = 518.93598, displayed at 100 with an explicit clipping label.
VlogQA KCM at 30/20% is the head extension documented in result.md.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]

def table(section):
    rows = [[v.strip() for v in line.strip('|').split('|')]
            for line in section.splitlines() if line.startswith('|')]
    return [dict(zip(rows[0], row)) for row in rows[2:]]

uvw = table((ROOT/'experiments/figure3/uvw/RESULTS.md').read_text(encoding='utf-8').split('![', 1)[0])
src = (ROOT/'experiments/result.md').read_text(encoding='utf-8')
vlog = src.split('# Kết quả thực nghiệm dataset VlogQA',1)[1]
dense = table(vlog.split('## 1.',1)[1].split('## 2.',1)[0])
kcm = table(vlog.split('## 2.',1)[1].split('## 3.',1)[0])
mask = table(vlog.split('## 3.',1)[1].split('## 4.',1)[0])

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,
                     'axes.labelsize':15,'axes.titlesize':18,
                     'axes.titleweight':'bold','text.color':'#142237',
                     'axes.labelcolor':'#24344c','xtick.color':'#34445c',
                     'ytick.color':'#34445c','axes.edgecolor':'#8498b3'})
fig, axes = plt.subplots(1,2,figsize=(14,5.4))
fig.subplots_adjust(left=.065,right=.985,bottom=.16,top=.77,wspace=.22)
styles = {'Mask-Tuning':('#0072B2','o'), 'KCM':('#D55E00','s'),
          'Dual-CP':('#00866A','^')}
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#D8E2EF',linewidth=.9)
    ax.set_axisbelow(True)
    ax.set_xlabel('FLOPs giữ lại (%)',labelpad=10)

ax = axes[0]
x = [90,80,70,60,50]
baseline = float(uvw[0]['100%'].replace(',','.'))
ax.axhline(baseline,color='#263247',ls='--',lw=1.8)
for name,(color,marker) in styles.items():
    row = next(r for r in uvw if r['Phương pháp']==name)
    y = [float(row[f'{r}%'].replace(',','.')) for r in x]
    if max(y)>100:
        ax.plot(x[:-1],y[:-1],color=color,marker=marker,lw=2.3,ms=6)
        ax.plot(x[-2:],[y[-2],100],color=color,marker=marker,ls='--',lw=2.3,ms=6)
        ax.plot(x[-1],100,marker=marker,mfc='white',mec=color,ms=7,mew=1.7)
        ax.annotate('518,94 → 100',xy=(50,100),xytext=(-12,-17),
                    textcoords='offset points',ha='right',color=color,fontsize=11)
    else:
        ax.plot(x,y,color=color,marker=marker,lw=2.3,ms=6)
ax.set(xlim=(92,48),ylim=(0,105),xticks=x,yticks=[0,20,40,60,80,100],
       ylabel='Test perplexity',title='UVW-2026 · GPT-2')

ax = axes[1]
baseline = next(float(r['F1 Test']) for r in dense if float(r['Flops'])==1)
ax.axhline(baseline,color='#263247',ls='--',lw=1.8)
for name,rows in [('Mask-Tuning',mask),('KCM',kcm),('Dual-CP',dense)]:
    key = 'Flops' if name=='Dual-CP' else 'FLOPs mục tiêu'
    rows = sorted((r for r in rows if float(r[key])<1),
                  key=lambda r:float(r[key]),reverse=True)
    color,marker = styles[name]
    ax.plot([100*float(r[key]) for r in rows],[float(r['F1 Test']) for r in rows],
            color=color,marker=marker,lw=2.3,ms=6)
ax.set(xlim=(92,18),ylim=(-2,74),xticks=[90,80,70,60,50,40,30,20],
       yticks=[0,10,20,30,40,50,60,70],ylabel='F1 test',
       title='VlogQA · PhoBERT-base-v2')

handles = [Line2D([],[],color='#263247',ls='--',lw=1.8,label='Dense')]
for name,(color,marker) in styles.items():
    handles.append(Line2D([],[],color=color,marker=marker,lw=2.3,ms=6,
                          label='Ours (Dual-CP)' if name=='Dual-CP' else name))
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.98),
           ncol=4,frameon=False,fontsize=14,handlelength=2.6,columnspacing=2)
out = ROOT/'docs/presentation/assets/uvw-vlogqa-pruning.png'
fig.savefig(out,dpi=240,facecolor='white')
plt.close(fig)
print(out)
