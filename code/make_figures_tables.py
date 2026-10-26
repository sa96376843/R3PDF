#!/usr/bin/env python3
"""Generate all R3PDF figures and LaTeX tables from experiment outputs."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patches
from scipy.stats import wilcoxon,binomtest
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from run_experiments import load_data,expand,fit_base,SEEDS

RES=ROOT/'results'
OUT=ROOT;FIG=OUT/'figures';TAB=OUT/'tables'
FIG.mkdir(parents=True,exist_ok=True);TAB.mkdir(parents=True,exist_ok=True)
C={'navy':'#183153','blue':'#2A6FBB','teal':'#1B998B','orange':'#E89C31','coral':'#D65A4A','purple':'#7868B2','gray':'#697386','light':'#EEF3F8'}
MC={'LR':C['gray'],'RF':C['orange'],'LightGBM':C['blue'],'Anchor':C['teal'],'MLP':C['purple'],'R3PDF':C['coral'],
    'ExtraTrees':'#B07A32','HistGB':'#4C78A8','SVM-RBF':'#8D6C9F','kNN':'#7F8C8D','XGBoost':'#3274A1',
    'LightGBM+Donor':'#69A9D1','ExtraTrees+Donor':'#D1A65A','XGBoost+Donor':'#65A6A0'}
MODEL_ORDER=['LR','SVM-RBF','kNN','MLP','RF','ExtraTrees','HistGB','LightGBM','XGBoost','Anchor',
             'LightGBM+Donor','ExtraTrees+Donor','XGBoost+Donor','R3PDF']
ATTACK_ORDER=[m for m in MODEL_ORDER if m not in ['LR','MLP']]
plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'grid.linewidth':.6,'figure.facecolor':'white','savefig.facecolor':'white','legend.frameon':False})

def save(fig,name):
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight',pad_inches=.04)
    fig.savefig(FIG/f'{name}.png',dpi=320,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

def panel_title(ax,text,**kwargs):
    opts={'loc':'left','fontweight':'bold','color':C['navy'],'pad':7};opts.update(kwargs);ax.set_title(text,**opts)

def meanstd(x):return f'{x.mean()*100:.2f}$\\pm${x.std()*100:.2f}'
def texsafe(s):return str(s).replace('_','\\_').replace('%','\\%')

def ranked_meanstd(main,model,metric,higher_better=True,ranks=None):
    """Descriptive best/second-best emphasis; no significance is implied."""
    if ranks is None:
        means=main.groupby('Model')[metric].mean()
        ordered=means.sort_values(ascending=not higher_better).index.tolist()
        ranks={m:i for i,m in enumerate(ordered)}
    text=meanstd(main.loc[main.Model==model,metric])
    if ranks.get(model)==0:return '\\textbf{'+text+'}'
    if ranks.get(model)==1:return '\\underline{'+text+'}'
    return text

def fig01():
    fig,ax=plt.subplots(figsize=(10.5,4.6));ax.set_xlim(0,14);ax.set_ylim(0,7);ax.axis('off')
    def box(x,y,w,h,title,body,color):
        p=patches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=.15',fc=color,ec=C['navy'],lw=1.0);ax.add_patch(p)
        ax.text(x+w/2,y+h-.45,title,ha='center',va='center',weight='bold',color=C['navy'],fontsize=9)
        ax.text(x+w/2,y+h/2-.25,body,ha='center',va='center',color=C['navy'],fontsize=7.8,linespacing=1.35)
    def arrow(x1,y1,x2,y2):ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=1.3,color=C['gray']))
    box(.2,2.25,2.0,2.4,'PDF feature record','31 static attributes\n+ document label',C['light'])
    box(2.8,3.95,2.25,2.1,'Value channel','$x_{ij}$: counts, flags,\nversions, sentinels','#E7F2FC')
    box(2.8,.9,2.25,2.1,'Validity channel','$m_{ij}$: malformed, negative,\nor ambiguous encoding','#E9F6F2')
    for x,t,b,c in [(5.8,'Metadata expert','size, pages, text,\nheader, encryption','#EEF3F8'),(8.35,'Structure expert','objects, streams,\nxrefs, filters','#EEF3F8'),(10.9,'Action expert','JS, AA, OpenAction,\nLaunch, EmbeddedFile','#FFF2E2')]:box(x,3.8,2.2,2.15,t,b,c)
    box(5.8,.65,2.2,2.05,'Clean full-feature anchor','350-tree joint model\noriginal training records','#E7F2FC')
    box(8.35,.65,2.2,2.05,'Gated reliability fusion','OOF router + 5% logit blend\nhigh-confidence rescue/veto','#F1ECF8')
    box(11.0,.65,2.7,2.05,'Calibrated decision','branch temperatures\n+ split-conformal set','#FCECE9')
    arrow(2.2,3.45,2.8,4.8);arrow(2.2,3.45,2.8,1.95)
    for x in [6.9,9.45,12.0]:arrow(5.05,3.0,x,3.8);arrow(x,3.8,9.45,2.7)
    arrow(5.05,1.95,5.8,1.68);arrow(8.0,1.68,8.35,1.68);arrow(10.55,1.68,11.0,1.68)
    ax.text(7,6.65,'R3PDF: clean anchoring, conservative reliability fusion, and uncertainty-aware triage',ha='center',weight='bold',fontsize=11,color=C['navy'])
    ax.text(7,.1,'Training-only donors affect the router; high-confidence gates preserve the clean anchor unless evidence is decisive.',ha='center',fontsize=8,color=C['gray'])
    save(fig,'fig01_framework')

def fig02():
    names,X,M,y,raw=load_data()
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.55));fig.subplots_adjust(wspace=.38)
    ax=axs[0];vals=[np.log1p(np.maximum(X.loc[y==c,'MetadataSize'],0)) for c in [0,1]]
    vp=ax.violinplot(vals,showmedians=True,widths=.8);forbody=[]
    for b,col in zip(vp['bodies'],[C['teal'],C['coral']]):b.set_facecolor(col);b.set_alpha(.55);b.set_edgecolor('white')
    for part in ['cmedians','cmins','cmaxes','cbars']:
        if part in vp:vp[part].set_color(C['navy'])
    rng=np.random.default_rng(3)
    for i,v in enumerate(vals,1):ax.scatter(rng.normal(i,.055,len(v)),v,s=2,alpha=.10,color=C['navy'],rasterized=True)
    ax.set_xticks([1,2],['Benign','Malicious']);ax.set_ylabel('log(1 + metadata size)');panel_title(ax,'A. Metadata-size distribution by class')
    ax=axs[1];feat=['Obj','Endobj','Stream','Endstream','JS','Javascript','OpenAction','Launch','EmbeddedFile','Header']
    mat=np.array([[M.loc[y==c,f+'_invalid'].mean()*100 for f in feat] for c in [0,1]])
    im=ax.imshow(mat,aspect='auto',cmap='YlOrRd',vmin=0,vmax=max(5,mat.max()));ax.set_xticks(range(len(feat)),feat,rotation=50,ha='right');ax.set_yticks([0,1],['Benign','Malicious']);panel_title(ax,'B. Class-conditional invalidity fingerprint');ax.grid(False)
    for i in range(2):
        for j in range(len(feat)):ax.text(j,i,f'{mat[i,j]:.1f}',ha='center',va='center',fontsize=6.5,color='white' if mat[i,j]>max(5,mat.max())*.55 else C['navy'])
    fig.colorbar(im,ax=ax,shrink=.72,label='Invalid values (%)')
    save(fig,'fig02_data_reliability')

def fig03(main):
    fig,axs=plt.subplots(1,3,figsize=(11.2,5.5),sharey=True);fig.subplots_adjust(wspace=.18)
    specs=[('F1','A. Detection F1 (%)',(76,100)),('TPR_at_1FPR','B. TPR at 1% FPR (%)',None),('ECE10','C. Expected calibration error (%)',None)]
    ypos=np.arange(len(MODEL_ORDER))[::-1];rng=np.random.default_rng(5)
    for ax,(metric,title,xlim) in zip(axs,specs):
        for yp,m in zip(ypos,MODEL_ORDER):
            vals=main.loc[main.Model==m,metric].values*100;col=MC[m]
            ax.scatter(vals,rng.normal(yp,.055,len(vals)),s=9,color=col,alpha=.32,edgecolor='none',zorder=2)
            ax.errorbar(vals.mean(),yp,xerr=vals.std(),fmt='D' if m=='R3PDF' else 'o',ms=5.2 if m=='R3PDF' else 4.0,
              color=col,mec='white',mew=.65,capsize=2.2,lw=1.35,zorder=4)
        ax.set_xlabel(title.split('. ',1)[1]);panel_title(ax,title.split('. ',1)[0]+'. '+title.split('. ',1)[1]);ax.grid(axis='y',alpha=.07);ax.grid(axis='x',alpha=.20)
        if xlim:ax.set_xlim(*xlim)
        else:
            vals=main[metric].values*100;span=max(vals.max()-vals.min(),.1);ax.set_xlim(max(0,vals.min()-.10*span),vals.max()+.12*span)
        ax.tick_params(axis='y',length=0)
    axs[0].set_yticks(ypos,MODEL_ORDER)
    for ax in axs[1:]:ax.tick_params(axis='y',labelleft=False)
    fig.text(.5,.015,'Points show five confirmatory splits; markers and whiskers show mean ± sample SD.',ha='center',fontsize=8,color=C['gray'])
    save(fig,'fig03_main_splits')

def fig04(main,attack):
    fig,axs=plt.subplots(1,2,figsize=(11.0,4.65),gridspec_kw={'width_ratios':[1.25,1]});fig.subplots_adjust(wspace=.28,bottom=.19)
    ax=axs[0];selected=['LightGBM','LightGBM+Donor','ExtraTrees','ExtraTrees+Donor','XGBoost','XGBoost+Donor','R3PDF']
    styles={m:('--' if m in ['LightGBM','ExtraTrees','XGBoost'] else '-') for m in selected}
    for m in selected:
        d=attack[attack.Model==m].groupby('Budget').Recall.agg(['mean','std'])*100
        ax.plot(d.index,d['mean'],marker='o',ms=4.2,lw=2.25 if m=='R3PDF' else 1.65,ls=styles[m],label=m,color=MC[m])
        ax.fill_between(d.index,d['mean']-d['std'],d['mean']+d['std'],alpha=.08,color=MC[m],linewidth=0)
    ax.set_xlabel('Modified mutable attributes, $k$');ax.set_ylabel('Malicious recall (%)');ax.set_xticks([0,2,4,8,12]);ax.set_xlim(-.25,12.25);ax.set_ylim(70,100.5)
    ax.legend(loc='lower left',ncol=2,fontsize=7.2,columnspacing=1.1,handlelength=2.6);panel_title(ax,'A. Matched attack trajectories')
    ax=axs[1];ordered=ATTACK_ORDER[::-1];yy=np.arange(len(ordered))
    for i,m in enumerate(ordered):
        vals=attack[(attack.Model==m)&(attack.Budget==12)].Recall.values*100
        ax.hlines(i,vals.min(),vals.max(),color=MC[m],lw=2.2,alpha=.26)
        ax.scatter(vals,np.full(len(vals),i),s=12,color=MC[m],alpha=.35,edgecolor='none')
        ax.scatter(vals.mean(),i,s=54 if m=='R3PDF' else 36,marker='D' if m=='R3PDF' else 'o',color=MC[m],edgecolor='white',linewidth=.65,zorder=3)
        ax.text(vals.mean()+.55,i,f'{vals.mean():.1f}',va='center',fontsize=6.8,color=MC[m])
    ax.set_yticks(yy,ordered,fontsize=7.4);ax.set_xlabel('Recall at $k=12$ (%)');ax.grid(axis='y',alpha=.06);ax.tick_params(axis='y',length=0)
    vals=attack[attack.Budget==12].Recall.values*100;ax.set_xlim(max(0,vals.min()-3),min(100,vals.max()+7));panel_title(ax,'B. All attack-tested models')
    fig.text(.5,.012,'Thin lines and small points in (B) show the split range and individual splits; large markers show means.',ha='center',fontsize=8,color=C['gray'])
    save(fig,'fig04_attack_trajectories')

def fig05(main):
    z=np.load(RES/f'predictions_{SEEDS[0]}.npz');y=z['y'];fig,ax=plt.subplots(figsize=(5.1,3.35))
    for m in ['LR','RF','LightGBM','Anchor','MLP','R3PDF']:
        p=z[m];conf=np.maximum(p,1-p);pred=(p>=.5).astype(int);cov=[];risk=[]
        for t in np.linspace(.5,.995,100):
            a=conf>=t;cov.append(a.mean());risk.append(((pred!=y)&a).sum()/max(a.sum(),1))
        ax.plot(np.array(cov)*100,np.array(risk)*100,lw=1.7,label=m,color=MC[m])
    ax.set_xlabel('Coverage (%)');ax.set_ylabel('Selective error (%)');ax.set_xlim(30,101);ax.set_ylim(bottom=0);panel_title(ax,'Risk–coverage operating curves');ax.legend(ncol=3,fontsize=7.3,columnspacing=1.0)
    save(fig,'fig05_risk_calibration')

def fig06(shift):
    piv=shift.pivot(index='Domain',columns='Model',values='F1')*100
    fig,ax=plt.subplots(figsize=(7.8,4.4));im=ax.imshow(piv.values,aspect='auto',cmap='viridis',vmin=piv.values.min()-1,vmax=100)
    ax.set_xticks(range(len(piv.columns)),piv.columns);ax.grid(False)
    n=shift.groupby('Domain').N.first();mr=shift.groupby('Domain').MaliciousRate.first()*100
    labels=[f'Domain {d}\n$n$={n[d]:,}; malicious={mr[d]:.0f}%' for d in piv.index]
    ax.set_yticks(range(len(piv.index)),labels,fontsize=7.5)
    for i in range(len(piv)):
        for j in range(len(piv.columns)):ax.text(j,i,f'{piv.iloc[i,j]:.1f}',ha='center',va='center',color='white' if piv.iloc[i,j]<95 else C['navy'],weight='bold',fontsize=8.5)
    fig.colorbar(im,ax=ax,shrink=.78,label='F1 (%)');panel_title(ax,'Cluster-held-out distribution shift: within-class domains')
    save(fig,'fig06_shift_mosaic')

def fig07(noise):
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.1));models=['LightGBM','R3PDF']
    for ax,metric,label in zip(axs,['F1','FPR'],['A. Detection quality under label noise','B. False-positive cost under label noise']):
        series={}
        for m in models:
            d=noise[noise.Model==m].groupby('NoiseRate')[metric].agg(['mean','std'])*100;series[m]=d
            ax.plot(d.index*100,d['mean'],'o-',ms=4.5,color=MC[m],label=m,lw=1.8);ax.fill_between(d.index*100,d['mean']-d['std'],d['mean']+d['std'],alpha=.12,color=MC[m],linewidth=0)
        for rate in series[models[0]].index:
            vals={m:series[m].loc[rate,'mean'] for m in models};close=abs(vals[models[0]]-vals[models[1]])<(.6 if metric=='F1' else 1.2)
            high=max(models,key=lambda m:vals[m]);low=min(models,key=lambda m:vals[m])
            for m in models:
                dy=(8 if m==high else -12) if close else 8;va='bottom' if dy>0 else 'top'
                ax.annotate(f'{vals[m]:.1f}',(rate*100,vals[m]),xytext=(0,dy),textcoords='offset points',ha='center',va=va,fontsize=6.8,color=MC[m])
        ax.set_xlabel('Training-label flip rate (%)');ax.set_ylabel(metric+' (%)');ax.set_xticks([0,5,10,20]);panel_title(ax,label);ax.legend(loc='best',fontsize=7.5)
    axs[0].set_ylim(95.5,99.7);axs[1].set_ylim(0,10.2)
    save(fig,'fig07_label_noise')

def fig08(ab):
    metrics=['F1','FPR','Coverage','SelectiveRisk','AttackRecall12'];variants=['Anchor only','No validity channel','No expert routing','No donor augmentation']
    short={'Anchor only':'Anchor only','No validity channel':'No validity','No expert routing':'No routing','No donor augmentation':'No donor'}
    d=ab.groupby('Variant')[metrics].mean();delta=(d.loc[variants]-d.loc['Full'])*100;delta[['FPR','SelectiveRisk']]*=-1
    titles=['A. F1 change','B. FPR reduction','C. Coverage change','D. Risk reduction','E. Attack recall']
    colors=[C['navy'],C['teal'],C['blue'],C['orange']]
    fig,axs=plt.subplots(1,5,figsize=(12.0,3.75),sharey=True);fig.subplots_adjust(wspace=.32,bottom=.23)
    yy=np.arange(len(variants))[::-1]
    for ax,metric,title in zip(axs,metrics,titles):
        vals=delta[metric].values
        for yp,name,col,v in zip(yy,variants,colors,vals):
            ax.plot([0,v],[yp,yp],color=col,lw=2.0,alpha=.35,zorder=2)
            ax.scatter(v,yp,s=48,color=col,edgecolor='white',linewidth=.7,zorder=3)
            ax.annotate(f'{0. if abs(v)<.0005 else v:+.2f}',(v,yp),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=6.8,color=col)
        ax.axvline(0,color=C['gray'],lw=.8,zorder=1);ax.set_xlabel('pp');panel_title(ax,title,fontsize=8.0);ax.grid(axis='y',alpha=.06);ax.tick_params(axis='y',length=0)
        span=max(np.abs(vals).max(),.06);ax.set_xlim(-span*1.48,span*1.48)
    axs[0].set_yticks(yy,[short[v] for v in variants],fontsize=7.5)
    for ax in axs[1:]:ax.tick_params(axis='y',labelleft=False)
    fig.text(.5,.012,'Deviation from Full in percentage points; positive values favor the variant. Horizontal scales differ by panel.',ha='center',fontsize=8,color=C['gray'])
    save(fig,'fig08_ablation_parallel')

def tabular_block(headers,rows,align=None):
    """Return one booktabs panel without creating a separate floating table."""
    align=align or ('l'+'r'*(len(headers)-1))
    return ['\\begin{tabular}{'+align+'}','\\toprule',
      ' & '.join(headers)+' \\\\','\\midrule']+[
      ' & '.join(map(str,r))+' \\\\' for r in rows]+[
      '\\bottomrule','\\end{tabular}']

def write_composite_table(name,caption,label,panels,note):
    """Combine related experiments in one numbered, double-column exhibit."""
    placement='!p' if name=='tab_main' else '!t'
    lines=['\\begin{table*}['+placement+']','\\centering',
      f'\\caption{{{caption}}}\\label{{{label}}}','\\scriptsize',
      '\\setlength{\\tabcolsep}{3.5pt}','\\renewcommand{\\arraystretch}{1.08}']
    for i,(title,headers,rows,align) in enumerate(panels):
        if i:lines+=['\\par\\vspace{7pt}']
        lines+=['\\par\\noindent\\textbf{'+title+'}\\par\\vspace{3pt}']
        lines+=tabular_block(headers,rows,align)
    lines+=['\\par\\vspace{4pt}',
      '\\begin{minipage}{\\textwidth}\\tiny '+note+'\\end{minipage}',
      '\\end{table*}']
    (TAB/f'{name}.tex').write_text('\n'.join(lines))

def holm_adjust(p):
    p=np.asarray(p,float);order=np.argsort(p);out=np.zeros(len(p));running=0.
    for rank,j in enumerate(order):
        running=max(running,(len(p)-rank)*p[j]);out[j]=min(1.,running)
    return out

def split_bootstrap(difference):
    d=np.asarray(difference,float)*100;rng=np.random.default_rng(20261024)
    means=d[rng.integers(0,len(d),(20000,len(d)))].mean(1)
    return d.mean(),*np.quantile(means,[.025,.975])

def fmt_p(p):return '$<$0.0001' if p<.0001 else f'{p:.4f}'

def statistical_analysis(main,attack):
    definitions=[('Clean F1','F1','all','Overall correctness'),('FPR','FPR','benign','Benign errors'),('Recall@$k{=}12$','Recall','attack','Malicious recall')]
    summaries=[];by_split=[]
    for label,metric,scope,test_label in definitions:
        if scope=='attack':
            x=attack[(attack.Model=='R3PDF')&(attack.Budget==12)].sort_values('Seed').Recall.values
            y=attack[(attack.Model=='LightGBM')&(attack.Budget==12)].sort_values('Seed').Recall.values
        else:
            x=main[main.Model=='R3PDF'].sort_values('Seed')[metric].values
            y=main[main.Model=='LightGBM'].sort_values('Seed')[metric].values
        raw=[]
        for seed in SEEDS:
            z=np.load(RES/(f'attack_predictions_{seed}.npz' if scope=='attack' else f'predictions_{seed}.npz'))
            yt=z['y'];pa=z['R3PDF_attack12'] if scope=='attack' else z['R3PDF'];pb=z['LightGBM_attack12'] if scope=='attack' else z['LightGBM']
            ca=(pa>=.5)==yt;cb=(pb>=.5)==yt;mask=np.ones(len(yt),bool) if scope=='all' else (yt==0 if scope=='benign' else yt==1)
            b=int((ca&~cb&mask).sum());c=int((~ca&cb&mask).sum());p=binomtest(b,b+c,.5).pvalue if b+c else 1.
            raw.append(p);by_split.append(dict(Comparison=label,Seed=seed,Scope=test_label,R3PDFOnlyCorrect=b,LightGBMOnlyCorrect=c,Discordant=b+c,McNemarP=p))
        adjusted=holm_adjust(raw)
        for row,p in zip(by_split[-len(SEEDS):],adjusted):row['HolmP']=p
        delta,lo,hi=split_bootstrap(x-y)
        summaries.append(dict(Comparison=label,DeltaPP=delta,CILowPP=lo,CIHighPP=hi,
          WilcoxonP=wilcoxon(x,y).pvalue,RecordTest=test_label,MaxHolmMcNemarP=max(adjusted)))
    pd.DataFrame(by_split).to_csv(RES/'mcnemar_by_split.csv',index=False)
    pd.DataFrame(summaries).to_csv(RES/'statistical_tests.csv',index=False)
    rows=[[s['Comparison'],f"{s['DeltaPP']:+.2f}",f"[{s['CILowPP']:+.2f},{s['CIHighPP']:+.2f}]",
      f"{s['WilcoxonP']:.4f}",s['RecordTest'],fmt_p(s['MaxHolmMcNemarP'])] for s in summaries]
    return rows

def extended_statistical_analysis(main,attack):
    """Exploratory paired comparisons; Holm correction is applied per metric."""
    rows=[]
    definitions=[('F1',main,None),('FPR',main,None),('Recall@k12',attack,12)]
    for label,frame,budget in definitions:
        metric='Recall' if budget is not None else label
        current=[]
        for model in MODEL_ORDER:
            if model=='R3PDF':continue
            a=frame[frame.Model=='R3PDF'];b=frame[frame.Model==model]
            if budget is not None:
                if not len(b):continue
                a=a[a.Budget==budget];b=b[b.Budget==budget]
            x=a.sort_values('Seed')[metric].to_numpy();y=b.sort_values('Seed')[metric].to_numpy()
            p=1. if np.allclose(x,y) else wilcoxon(x,y).pvalue
            delta,lo,hi=split_bootstrap(x-y)
            row=dict(Metric=label,Comparator=model,DeltaPP=delta,CILowPP=lo,CIHighPP=hi,WilcoxonP=p)
            rows.append(row);current.append(row)
        adjusted=holm_adjust([r['WilcoxonP'] for r in current])
        for r,p in zip(current,adjusted):r['HolmPWithinMetric']=p
    pd.DataFrame(rows).to_csv(RES/'extended_pairwise_tests.csv',index=False)


def tables(main,attack,ab,shift,noise):
    latency=pd.read_csv(RES/'all_inference_latency.csv')
    frozen=pd.read_csv(RES/'frozen_sensitivity.csv')
    gate=pd.read_csv(RES/'gate_sensitivity.csv')

    # Table: unified model-family benchmark (formerly main, triage, efficiency).
    rows=[];rank_specs=[('F1',True),('FPR',False),('TPR_at_1FPR',True),
                        ('PartialAUC_1FPR',True),('ECE10',False)]
    ranks={metric:{m:i for i,m in enumerate(main.groupby('Model')[metric].mean().sort_values(ascending=not high).index)}
           for metric,high in rank_specs}
    attack_means=attack[attack.Budget==12].groupby('Model').Recall.mean().sort_values(ascending=False)
    attack_ranks={m:i for i,m in enumerate(attack_means.index)}
    for m in MODEL_ORDER:
        if m in attack_ranks:
            a=attack[(attack.Model==m)&(attack.Budget==12)].Recall;text=meanstd(a)
            if attack_ranks[m]==0:text='\\textbf{'+text+'}'
            elif attack_ranks[m]==1:text='\\underline{'+text+'}'
        else:text='--'
        rows.append([m,ranked_meanstd(main,m,'F1',True,ranks['F1']),
          ranked_meanstd(main,m,'FPR',False,ranks['FPR']),
          ranked_meanstd(main,m,'TPR_at_1FPR',True,ranks['TPR_at_1FPR']),
          ranked_meanstd(main,m,'PartialAUC_1FPR',True,ranks['PartialAUC_1FPR']),
          ranked_meanstd(main,m,'ECE10',False,ranks['ECE10']),text])
    operating_rows=[]
    for m in MODEL_ORDER:
        d=main[main.Model==m];lat=latency[latency.Model==m]
        inference=(f"{lat.MillisecondsPer1000.mean():.1f}$\\pm${lat.MillisecondsPer1000.std():.1f}"
                   if len(lat) else '--')
        operating_rows.append([m,meanstd(d.Coverage),meanstd(d.SelectiveRisk),
          f'{d.AverageSetSize.mean():.3f}',f'{d.EmptySetRate.mean()*100:.2f}',
          f'{d.DoubleSetRate.mean()*100:.2f}',
          f'{d.TrainSeconds.mean():.3f}$\\pm${d.TrainSeconds.std():.3f}',inference,
          f'{d.Brier.mean():.4f}$\\pm${d.Brier.std():.4f}'])
    write_composite_table('tab_main',
      'Unified model-family benchmark for detection, constrained evasion, triage, calibration, and cost.',
      'tab:main',[
      ('A. Clean detection and malicious recall at the maximum attack budget',
       ['Model','F1 (\\%)','FPR (\\%)','TPR@1\\%FPR','pAUC@1\\%FPR','ECE (\\%)','Recall@$k{=}12$'],rows,None),
      ('B. Conformal operating profile, training cost, and single-thread inference',
       ['Model','Coverage (\\%)','Risk (\\%)','Mean $|\\Gamma|$','Empty (\\%)','Both (\\%)',
        'Train (s)','Infer. (ms/1k)','Brier'],operating_rows,None)],
      'Entries are mean $\\pm$ sample SD over five confirmatory splits; low-FPR values are percentages. Bold and underline denote the best and second-best descriptive means in (A), not statistical significance. pAUC is McClish-standardized at maximum FPR 0.01. The attack freezes six action fields; LR and MLP were not attack- or latency-tested. Empty and two-label sets are referred under the nominal 90\\% construction. Inference uses median whole-test-batch timing after two warm-ups; OOF fitting occurs only during training.')

    # Table: all attack budgets plus both sensitivity analyses.
    attack_rows=[]
    for m in ATTACK_ORDER:
        row=[m]
        for k in [0,2,4,8,12]:row.append(meanstd(attack[(attack.Model==m)&(attack.Budget==k)].Recall))
        attack_rows.append(row)
    frozen_rows=[]
    for nf in [6,3,0]:
        l=frozen[(frozen.FrozenCount==nf)&(frozen.Model=='LightGBM')].Recall.mean()*100
        r=frozen[(frozen.FrozenCount==nf)&(frozen.Model=='R3PDF')].Recall.mean()*100
        frozen_rows.append([nf,f'{l:.2f}',f'{r:.2f}',f'{r-l:+.2f}'])
    gate_rows=[]
    for parameter,values in [('rescue',[.90,.95,.98,.99,1.0]),('veto',[0.0,.01,.05,.10])]:
        for value in values:
            d=gate[(gate.Parameter==parameter)&np.isclose(gate.Value,value)]
            gate_rows.append([parameter,f'{value:.2f}',meanstd(d.F1),meanstd(d.FPR),meanstd(d.AttackRecall12)])
    write_composite_table('tab_attack',
      'Constrained feature-space evasion and sensitivity to attack constraints and routing gates.',
      'tab:attack',[
      ('A. Malicious recall across all attack-tested models and budgets',
       ['Model','$k{=}0$','$k{=}2$','$k{=}4$','$k{=}8$','$k{=}12$'],attack_rows,None),
      ('B. Frozen action-field sensitivity at $k=12$',
       ['$|\\mathcal F|$','LightGBM recall','R3PDF recall','$\\Delta$ recall'],frozen_rows,None),
      ('C. Post-confirmatory rescue- and veto-gate sensitivity',
       ['Gate','Value','F1 (\\%)','FPR (\\%)','Recall@$k{=}12$ (\\%)'],gate_rows,None)],
      'All entries are mean percentages $\\pm$ sample SD over five matched splits, except the three means in (B). Benign records are not modified. The primary attack freezes JS, Javascript, AA, OpenAction, Launch, and EmbeddedFile; (B) also freezes only JS, Javascript, and OpenAction, or none. Rescue varies with veto 0.01; veto varies with rescue 0.98. Rescue 1.00 and veto 0.00 disable their overrides. Sensitivity results are descriptive and were not used to retune the frozen method. This is not an executable PDF attack.')

    # Table: component evidence and prespecified inferential diagnostics.
    ablation_rows=[]
    for v in ['Anchor only','Full','No validity channel','No expert routing','No donor augmentation']:
        d=ab[ab.Variant==v]
        ablation_rows.append([v,meanstd(d.F1),meanstd(d.FPR),meanstd(d.Coverage),
          meanstd(d.SelectiveRisk),meanstd(d.AttackRecall12)])
    stats_rows=statistical_analysis(main,attack)
    write_composite_table('tab_ablation',
      'Component behavior and paired statistical evidence.',
      'tab:ablation',[
      ('A. Anchor control and component ablation',
       ['Variant','F1 (\\%)','FPR (\\%)','Coverage (\\%)','Risk (\\%)','Recall@$k{=}12$ (\\%)'],ablation_rows,None),
      ('B. R3PDF minus LightGBM: paired effects and complementary tests',
       ['Metric','$\\Delta$ (pp)','95\\% split CI','Wilcoxon $p$','McNemar scope','Max Holm $p$'],stats_rows,None)],
      'Panel (A) reports mean $\\pm$ sample SD over five splits; attack recall uses the six-field frozen set. Anchor only uses the same 350-tree model as the R3PDF clean branch. No variant dominates every criterion. In (B), intervals resample the five paired split differences 20,000 times and remain coarse. Exact McNemar tests are computed separately within each split; the last column is the largest Holm-adjusted $p$-value across splits, avoiding pooled reuse of recurring records. Non-significance does not establish equivalence.')

    # Table: controlled shift and label-noise stress tests, including adverse costs.
    shift_rows=[]
    for dom in sorted(shift.Domain.unique()):
        block=shift[shift.Domain==dom];row=[f'Domain {dom}',int(block.N.iloc[0]),
          f'{block.MaliciousRate.iloc[0]*100:.1f}']
        for m in ['RF','LightGBM','R3PDF']:
            row.append(f"{block[block.Model==m].F1.iloc[0]*100:.2f}")
        for m in ['LightGBM','R3PDF']:
            row.append(f"{block[block.Model==m].CoverageGap.iloc[0]*100:.2f}")
        for m in ['LightGBM','R3PDF']:
            row.append(f"{block[block.Model==m].SelectiveRisk.iloc[0]*100:.2f}")
        shift_rows.append(row)
    noise_rows=[]
    for rate in [0,.05,.1,.2]:
        row=[f'{rate*100:.0f}\\%']
        for m in ['LightGBM','R3PDF']:
            d=noise[(noise.Model==m)&(noise.NoiseRate==rate)]
            row.extend([meanstd(d.F1),meanstd(d.FPR),meanstd(d.AUC)])
        noise_rows.append(row)
    write_composite_table('tab_shift',
      'Controlled distribution shift and symmetric training-label noise.',
      'tab:shift',[
      ('A. Cluster-held-out detection and conformal behavior',
       ['Domain','$n$','Mal. (\\%)','RF F1','LGBM F1','R3 F1',
        'LGBM $\\Delta_{\\mathrm{cov}}$','R3 $\\Delta_{\\mathrm{cov}}$',
        'LGBM risk','R3 risk'],shift_rows,None),
      ('B. Detection quality and false-positive cost under training-label flips',
       ['Noise','LGBM F1','LGBM FPR','LGBM AUC','R3 F1','R3 FPR','R3 AUC'],noise_rows,None)],
      'Panel (A) reports percentages for F1, coverage gap, and accepted-record selective risk. $\\Delta_{\\mathrm{cov}}$ is the absolute difference between calibration and domain singleton-acceptance coverage. Domains with $n<50$ are descriptive only; this is not temporal drift. Panel (B) reports mean $\\pm$ sample SD over three seeds, with F1, FPR, and AUC in percentages. Calibration and test labels remain clean.')
    extended_statistical_analysis(main,attack)

def main_run():
    main=pd.read_csv(RES/'all_main.csv');attack=pd.read_csv(RES/'all_attack.csv');ab=pd.read_csv(RES/'ablation.csv');shift=pd.read_csv(RES/'shift.csv');noise=pd.read_csv(RES/'noise.csv')
    for f,args in [(fig01,()),(fig02,()),(fig03,(main,)),(fig04,(main,attack)),(fig05,(main,)),(fig06,(shift,)),(fig07,(noise,)),(fig08,(ab,))]:f(*args);print(f.__name__,flush=True)
    tables(main,attack,ab,shift,noise)
if __name__=='__main__':main_run()
