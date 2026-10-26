"""Deterministic empirical inserts and exact formula layers for two diagrams."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0,str(Path(__file__).resolve().parent))
from redraw_experiments import P,STYLE,IN,ROOT,MM
OUT=ROOT/'components';e=json.loads((IN/'evidence.json').read_text())
plt.rcParams.update({'font.size':7,'axes.labelsize':7,'xtick.labelsize':6.4,'ytick.labelsize':6.4})
def canvas(w,h):
    fig,ax=plt.subplots(figsize=(w*MM,h*MM));fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');return fig,ax
def save(fig,n):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{n}.{ext}',dpi=500,facecolor='white')
    plt.close(fig)
def tab(ax,headers,rows,xs,top=.72,dy=.14,size=6.8):
    for x,t in zip(xs,headers):ax.text(x,top,t,ha='left',va='center',fontweight='bold',fontsize=size)
    ax.plot([.01,.99],[top-dy*.46]*2,color=P['support'],lw=.6)
    for k,row in enumerate(rows):
        yy=top-dy*(k+1)
        if k%2==0:ax.add_patch(Rectangle((.01,yy-dy*.43),.98,dy*.86,facecolor=P['mist'],edgecolor='none',zorder=0))
        for x,t in zip(xs,row):ax.text(x,yy,str(t),ha='left',va='center',fontsize=size)

# Actual record #12, source-order selection independent of model outcomes.
fig,ax=canvas(27,34)
ax.text(.5,.96,'Record #12',ha='center',va='top',fontsize=7.5,fontweight='bold')
ax.text(.5,.85,'Malicious · training split',ha='center',va='top',fontsize=5.8)
fields=e['parser_case']['fields']
rows=[(r['field'],f"{r['value']:g}",r['invalid']) for r in fields]
tab(ax,['Field','x','m'],rows,[.02,.69,.88],top=.66,dy=.12,size=6.1)
ax.text(.5,.06,'Observed parsed values',ha='center',fontsize=5.8,color=P['muted'])
save(fig,'framework_input')

fig,ax=canvas(55,26)
tab(ax,['Field','Before → after','m'],[
 ['XrefLength','16 → 21','0 → 0'],['TitleCharacters','16 → 0','0 → 0'],
 ['Images','−1 → 1','1 → 0'],['Text','−1 → 0','1 → 0']], [.02,.47,.84],top=.91,dy=.17,size=6.3)
ax.text(.5,.035,'Real training pair: #4996 ← #6257; action fields fixed.',ha='center',fontsize=5.6,color=P['muted'])
save(fig,'donor_example')

fig,ax=canvas(55,26)
ax.text(.02,.92,r'Calibrated anchor $\tilde a$; router $\tilde p$',fontsize=7,va='top')
lines=[r'Rescue: $\tilde a<0.5$, $\tilde p>0.98$  $\Rightarrow q=\tilde p$',
 r'Veto: $\tilde a\geq0.5$, $\tilde p<0.01$  $\Rightarrow q=\tilde p$',
 r'Otherwise: $q=\sigma(0.95\,\mathrm{logit}\,\tilde a$',r'$+\;0.05\,\mathrm{logit}\,\tilde p)$']
for yy,t in zip([.68,.46,.24,.07],lines):ax.text(.02 if yy!=.07 else .44,yy,t,fontsize=6.8,va='center')
save(fig,'gate_rules')

fig,ax=canvas(48,26)
ax.text(.5,.94,r'$\Gamma(x)=\{y:1-p_y\leq\hat q\}$',ha='center',va='top',fontsize=9)
ax.text(.5,.68,r'$p_0=1-q,\;p_1=q$; target coverage 90%',ha='center',fontsize=6.5)
ax.text(.5,.48,'Singleton → accept; otherwise → refer',ha='center',fontsize=6.3)
ax.axhline(.37,xmin=.03,xmax=.97,color=P['support'],lw=.6)
ax.text(.5,.25,'Seed 223: 1,815 accepted / 190 referred',ha='center',fontsize=6.2)
ax.text(.5,.08,'2 errors among accepted · 2,005 test records',ha='center',fontsize=5.8,color=P['muted'])
save(fig,'calibration_triage')

# Motivation panel 1: measured class-conditional invalidity plus literal parser example.
fig=plt.figure(figsize=(54*MM,31*MM));ax=fig.add_axes([.26,.46,.69,.40])
v=np.array([37/4468,1908/5555])*100
ax.barh([1,0],v,color=[P['sage'],P['lavender']],edgecolor=[P['moss'],STYLE['R3PDF'][0]],height=.5,lw=.7)
for i,x in zip([1,0],v):ax.text(x+.8,i,f'{x:.1f}%',va='center',fontsize=6.7)
ax.set_yticks([1,0],['Benign','Malicious']);ax.set_xlim(0,43);ax.set_xticks([0,20,40]);ax.set_xlabel('')
ax.tick_params(axis='y',length=0);ax.spines[['left','top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.text(.04,.97,'Observed parsing unreliability',fontsize=7.4,weight='bold',va='top')
fig.text(.5,.28,'Records with ≥1 invalid field (%)',fontsize=6.2,ha='center')
fig.text(.04,.15,'Actual row #12:  JS = "1(1)" → x = 1, m = 1',fontsize=6.2)
fig.text(.04,.02,'37 / 4,468 benign; 1,908 / 5,555 malicious.',fontsize=6.2,color=P['muted'])
save(fig,'motivation_invalidity')

attack=pd.read_csv(IN/'all_attack.csv');fig,ax=plt.subplots(figsize=(54*MM,31*MM));fig.subplots_adjust(left=.22,right=.97,top=.78,bottom=.36)
for m in ['LightGBM','LightGBM+Donor','R3PDF']:
    d=attack[attack.Model==m].groupby('Budget').Recall.agg(['mean','std'])*100;c,mk,ls=STYLE[m]
    ax.plot(d.index,d['mean'],color=c,marker=mk,ms=2.5,lw=1,ls=ls,label=m)
    ax.fill_between(d.index,d['mean']-d['std'],d['mean']+d['std'],color=c,alpha=.13,linewidth=0)
ax.set(xlim=(-.3,12.3),ylim=(68,101),xticks=[0,4,8,12],yticks=[70,85,100]);ax.set_xlabel('Modified attributes, k',fontsize=6.2,labelpad=1);ax.set_ylabel('Recall (%)',fontsize=6.2,labelpad=1);ax.grid(axis='y',alpha=.2)
fig.text(.04,.97,'Feature-space evasion stress test',fontsize=7.4,weight='bold',va='top')
fig.legend(ax.get_legend_handles_labels()[0],['LGBM','LGBM+Donor','R3PDF'],loc='lower center',bbox_to_anchor=(.52,-.005),fontsize=5.4,ncol=3,handlelength=1.3,columnspacing=.8)
save(fig,'motivation_evasion')

z=np.load(IN/'predictions_223.npz');p=z['R3PDF'];y=z['y'];conf=np.maximum(p,1-p);err=(p>=.5)!=y
bins=[.5,.8,.9,.98,1.0000001];rows=[]
for i,(lo,hi) in enumerate(zip(bins[:-1],bins[1:])):
    mask=(conf>=lo)&(conf<hi);rows.append([f'{lo:.2f}–{min(hi,1):.2f}',int(mask.sum()),int((mask&err).sum())])
assert sum(r[1] for r in rows)==2005 and sum(r[2] for r in rows)==11
fig,ax=canvas(54,31)
ax.text(.04,.97,'Confidence is not correctness',fontsize=7.4,weight='bold',va='top')
tab(ax,['Confidence','Records','Errors'],rows,[.04,.52,.80],top=.76,dy=.14,size=6.8)
ax.text(.04,.09,'R3PDF · seed 223 · held-out test predictions',fontsize=5.9,color=P['muted'])
save(fig,'motivation_confidence')
(ROOT/'qa/component_values.json').write_text(json.dumps(dict(invalidity_percentages=v.tolist(),confidence_bins=rows,source_seed=223),indent=2),encoding='utf-8')
print('Seven empirical/formula inserts generated by deterministic Python code.')
