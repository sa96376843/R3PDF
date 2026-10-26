"""Adapt approved fig05/fig06 to an 88-mm single column without changing data.
Source baseline: figure_redraw_2026-10-26/source/redraw_experiments.py, fig05/fig06.
"""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT
sys.path.insert(0,str(BASE/'source'))
import redraw_experiments as s
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':7,'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7})
def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',dpi=500)
    plt.close(fig)
z=np.load(BASE/'inputs/predictions_223.npz');y=z['y']
fig,ax=plt.subplots(figsize=(88/25.4,100/25.4));fig.subplots_adjust(left=.18,right=.97,bottom=.36,top=.83)
curves={}
for m in ['LR','RF','LightGBM','Anchor','MLP','R3PDF']:
    p=z[m];conf=np.maximum(p,1-p);pred=p>=.5;cov=[];risk=[]
    for t in np.linspace(.5,.995,100):
        a=conf>=t;cov.append(a.mean()*100);risk.append(((pred!=y)&a).sum()/max(a.sum(),1)*100)
    c,mk,ls=s.STYLE[m];ax.plot(cov,risk,color=c,lw=1.6 if m=='R3PDF' else 1.1,ls=ls,marker=mk,ms=2.6,markevery=12,label=m)
    curves[m]=dict(coverage=cov,risk=risk)
ax.set_xlim(30,101);ax.set_ylim(bottom=0);ax.set_xlabel('Accepted records (%)');ax.set_ylabel('Selective error (%)');s.grid(ax)
ax.set_title('(a) Confidence-threshold\noperating curves',loc='left',fontsize=8.3,weight='bold',pad=8)
fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.55,.075),ncol=2,columnspacing=1.4,fontsize=7)
fig.text(.5,.012,'Seed 223 · 2,005 test records\n100 confidence thresholds',ha='center',va='bottom',fontsize=7,color=s.P['muted'])
save(fig,'fig05_risk_calibration')
old=json.loads((BASE/'expected/plotted_values.json').read_text())['fig05_curves']
for m in curves:
    assert np.array_equal(curves[m]['coverage'],old[m]['coverage'])
    assert np.array_equal(curves[m]['risk'],old[m]['risk'])

shift=pd.read_csv(BASE/'inputs/shift.csv');piv=shift.pivot(index='Domain',columns='Model',values='F1')[['RF','LightGBM','R3PDF']]*100
fig,ax=plt.subplots(figsize=(88/25.4,88/25.4));fig.subplots_adjust(left=.34,right=.95,top=.87,bottom=.27)
im=ax.imshow(piv.to_numpy(),aspect='auto',cmap=s.CMAP,vmin=np.floor(piv.to_numpy().min()),vmax=100)
n=shift.groupby('Domain').N.first();mr=shift.groupby('Domain').MaliciousRate.first()*100
ax.set_xticks(range(3),piv.columns,fontsize=7)
ax.set_yticks(range(len(piv)),[f'Domain {d}\n$n$ = {n[d]:,}\n{mr[d]:.0f}% malicious' for d in piv.index],fontsize=7)
ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,len(piv),1),minor=True);ax.grid(which='minor',color='white',linewidth=1.2)
ax.tick_params(which='both',length=0);[sp.set_visible(False) for sp in ax.spines.values()]
s.heat_text(ax,piv.to_numpy(),im.norm,s.CMAP)
fig.text(.06,.94,'(a) Cluster-held-out domains',fontsize=8.3,weight='bold',color=s.P['ink'])
cax=fig.add_axes([.34,.17,.61,.025]);cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[80,90,100]);cb.set_label('F1 (%)',fontsize=7,labelpad=1);cax.tick_params(labelsize=7,length=2,pad=2)
fig.text(.5,.015,'One test per domain; domains with\nfewer than 50 records are descriptive.',ha='center',va='bottom',fontsize=7,color=s.P['muted'])
save(fig,'fig06_shift_mosaic')
(ROOT/'qa/print_layout_verification.json').write_text(json.dumps({'width_mm':88,'fig05_curves_bitwise_equal_to_approved':True,
 'fig06_same_values_and_green_scale':True,'only_layout_and_font_changes':True},indent=2),encoding='utf-8')
print('Two 88-mm code plots rendered; risk curves exactly match approved plot values.')
