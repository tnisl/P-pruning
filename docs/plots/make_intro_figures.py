from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

OUT=Path(__file__).resolve().parents[2]/'docs/presentation/assets'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'none'})
INK='#182B45'; MUTED='#68778D'; BLUE='#4578D4'; TEAL='#159A89'; ORANGE='#D99136'
PALE='#F2F5FA'; LINE='#DDE5F0'
def canvas(h):
    f,a=plt.subplots(figsize=(13,h)); f.subplots_adjust(0,0,1,1)
    a.set(xlim=(0,13),ylim=(0,h));a.axis('off');return f,a

def rect(a,x,y,w,h,fill=PALE,edge='none',r=.14,lw=1):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fill,edgecolor=edge,linewidth=lw))

def text(a,x,y,s,size=12,color=INK,weight='normal',ha='center'):
    a.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va='center',linespacing=1.45)

def arrow(a,x,y,z,color=MUTED):
    a.annotate('',xy=(z,y),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.7,color=color,mutation_scale=13))

def badge(a,x,y,label,color):
    a.add_patch(Circle((x,y),.15,facecolor=color,edgecolor='none'));text(a,x,y,label,9,'white','bold')

def grid(a,x,y,cols,rows,color,keep=None):
    for i in range(rows):
        for j in range(cols):
            c=color if keep is None or (i,j) in keep else '#DFE5EF'
            rect(a,x+j*.30,y+i*.30,.22,.22,c,r=.04)

def save(f,n):
    f.savefig(OUT/f'{n}.png',dpi=260,facecolor='white',bbox_inches='tight',pad_inches=.10)
    plt.close(f)

f,a=canvas(3.65)
for x in [.2,4.65,9.1]:rect(a,x,.55,3.65,2.75,'#F6F8FC')
for x,n,label in [(.45,'01','MÔ HÌNH PRETRAINED'),(4.9,'02','STRUCTURED PRUNING'),(9.35,'03','MÔ HÌNH GỌN')]:
    badge(a,x+.15,3.02,n,TEAL if n=='03' else BLUE)
    text(a,x+.48,3.02,label,10,INK,'bold','left')
grid(a,1.20,1.10,6,4,BLUE)
text(a,2.025,.25,'Nhiều head và neuron',11,MUTED)
keep={(0,0),(0,2),(0,5),(1,1),(1,3),(2,0),(2,4),(3,2),(3,5)}
grid(a,5.65,1.10,6,4,BLUE,keep)
for i,j in [(0,1),(1,0),(2,2),(3,3)]:
    x=5.65+j*.3+.11;y=1.1+i*.3+.11
    a.plot([x-.065,x+.065],[y-.065,y+.065],color=ORANGE,lw=1.6)
    a.plot([x-.065,x+.065],[y+.065,y-.065],color=ORANGE,lw=1.6)
text(a,6.475,.25,'Loại bỏ các thành phần dư thừa',11,MUTED)
grid(a,10.45,1.25,3,3,TEAL)
text(a,10.925,.25,'Ít thành phần cần tính toán hơn',11,MUTED)
arrow(a,3.98,1.86,4.5);arrow(a,8.43,1.86,8.95)
save(f,'intro-structured-pruning')

f,a=canvas(5.55)
cards=[(.15,'01','Retraining-based Pruning','DynaBERT / EBERT',
        'Cắt mô hình rồi huấn luyện lại','Tốn thêm chi phí phục hồi chất lượng'),
       (4.5,'02','Retraining-free Pruning','Mask-Tuning (2022) / KCM (2023)',
        'Fine-tune đầy đủ rồi mới cắt','Chưa giảm chi phí fine-tune'),
       (8.85,'03','Pruning before Fine-tuning','Sajjad et al. (2023)',
        'Loại bỏ nguyên layer trước fine-tune','Mức cắt thô; khó chọn số layer')]
for x,n,title,source,desc,limit in cards:
    rect(a,x,1.95,4.0,3.3,'#F5F7FC')
    badge(a,x+.35,4.87,n,BLUE)
    text(a,x+.22,4.34,title,12.2,INK,'bold','left')
    text(a,x+.22,3.96,source,9.3,MUTED,ha='left')
    text(a,x+2,3.35,desc,10.1,INK)
    a.plot([x+.23,x+3.77],[2.95,2.95],color=LINE,lw=1)
    text(a,x+.22,2.65,'HẠN CHẾ',9,ORANGE,'bold','left')
    text(a,x+.22,2.30,limit,10.1,INK,ha='left')
    a.annotate('',xy=(x+2,1.35),xytext=(x+2,1.86),arrowprops=dict(arrowstyle='-|>',color=TEAL,lw=1.6))
rect(a,.15,.15,12.7,1.1,'#EAF7F3',r=.15)
text(a,.42,.91,'HƯỚNG GIẢI QUYẾT CỦA PAPER',9,TEAL,'bold','left')
text(a,.42,.53,'Cắt head và neuron theo tác vụ trước khi fine-tune',15,INK,'bold','left')
text(a,12.55,.68,'P-pruning + Dual-CP',12,TEAL,'bold','right')
save(f,'intro-related-work')

f,a=canvas(2.55)
steps=[(.15,'01','Đầu vào tác vụ','Không cần nhãn'),
       (4.55,'02','Gom cụm head / neuron','Dựa trên activation tương tự'),
       (8.95,'03','Giữ đại diện, cắt phần còn lại','Một đại diện trong mỗi cụm')]
for x,n,title,sub in steps:
    color=TEAL if n=='03' else BLUE
    rect(a,x,.43,3.9,1.65,'#EDF8F5' if n=='03' else '#F2F5FC')
    badge(a,x+.30,1.76,n,color)
    text(a,x+1.95,1.30,title,12,INK,'bold')
    text(a,x+1.95,.85,sub,10,MUTED)
    if n!='03': arrow(a,x+4.00,1.25,x+4.29)
save(f,'intro-dual-cp')
