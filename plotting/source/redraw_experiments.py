"""Standalone redraw of existing R3PDF fig02--fig08; no training or manuscript edits.

Adapted from original_make_figures_tables.py (complete baseline retained beside
this file). Measurements, methods, splits and figure semantics are retained.
The fig03 whiskers now use ddof=1 to match the stated sample SD definition.
"""
from pathlib import Path
import json, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'inputs'; OUT=ROOT/'figures'; QA=ROOT/'qa'
P={'mist':'#F7FBF5','pale':'#E1F0E4','aqua':'#C7E0D1','sage':'#9DC499',
   'moss':'#5E8F6A','olive':'#A7B688','lavender':'#DCC6EA','lilac':'#A987C9',
   'support':'#B7C5A7','ink':'#2F4F3A','muted':'#6B7280'}
def blend(a,b,t): return to_hex(np.array(to_rgb(a))*(1-t)+np.array(to_rgb(b))*t)
def dark(c): return blend(c,P['ink'],.28)
MODEL_ORDER=['LR','SVM-RBF','kNN','MLP','RF','ExtraTrees','HistGB','LightGBM',
             'XGBoost','Anchor','LightGBM+Donor','ExtraTrees+Donor','XGBoost+Donor','R3PDF']
STYLE={
 'LR':(P['muted'],'o','--'), 'SVM-RBF':(dark(P['lavender']),'s',':'),
 'kNN':(dark(P['support']),'v','-.'),'MLP':(dark(P['lavender']),'^','--'),
 'RF':(dark(P['olive']),'P','-.'),'ExtraTrees':(dark(P['olive']),'s','--'),
 'HistGB':(dark(P['sage']),'v',':'),'LightGBM':(P['moss'],'o','--'),
 'XGBoost':(dark(P['aqua']),'^','--'),'Anchor':(P['ink'],'P',':'),
 'LightGBM+Donor':(P['moss'],'o','-'),'ExtraTrees+Donor':(dark(P['olive']),'s','-'),
 'XGBoost+Donor':(dark(P['aqua']),'^','-'),'R3PDF':(dark(P['lilac']),'D','-')}
FILL={m: (P['lilac'] if m=='R3PDF' else c) for m,(c,_,_) in STYLE.items()}
CMAP=LinearSegmentedColormap.from_list('r3_green',[P['mist'],P['aqua'],P['sage'],P['moss'],P['ink']])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.2,
 'axes.titlesize':9,'xtick.labelsize':7.3,'ytick.labelsize':7.3,
 'text.color':P['ink'],'axes.labelcolor':P['ink'],'axes.edgecolor':P['muted'],
 'xtick.color':P['muted'],'ytick.color':P['muted'],'axes.linewidth':.65,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
 'grid.color':P['support'],'grid.alpha':.30,'grid.linewidth':.55,
 'legend.frameon':False,'legend.fontsize':7.2,'figure.facecolor':'white',
 'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'lines.solid_capstyle':'round'})
MM=1/25.4
artifacts=[]; values={}
def label(ax,mark,title):
    ax.set_title(f'({mark})  {title}',loc='left',fontweight='semibold',pad=8)
def grid(ax,axis='y'):
    ax.set_axisbelow(True);ax.grid(axis=axis)
def save(fig,name,width_mm,description):
    fig.canvas.draw()
    outside=[]; renderer=fig.canvas.get_renderer();fw,fh=fig.canvas.get_width_height()
    # Boundary check supplements visual review. Deliberate invisible tick text is ignored.
    hidden_ticks=set()
    for ax in fig.axes:
        for axis in [ax.xaxis,ax.yaxis]:
            low,high=sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not low<=tick.get_loc()<=high:
                    hidden_ticks.update([tick.label1,tick.label2])
    for t in fig.findobj(matplotlib.text.Text):
        if t in hidden_ticks: continue
        if t.get_visible() and t.get_text() and t.get_alpha()!=0:
            b=t.get_window_extent(renderer)
            if b.width and b.height and (b.x0 < -1 or b.y0 < -1 or b.x1>fw+1 or b.y1>fh+1):
                outside.append(t.get_text())
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=500)
    artifacts.append(dict(id=name,width_mm=width_mm,description=description,
        files=[f'figures/{name}.{e}' for e in ['pdf','svg','png']],text_outside_canvas=outside))
    plt.close(fig)
def note(fig,text,y=.02): fig.text(.5,y,text,ha='center',va='bottom',fontsize=7,color=P['muted'])
def heat_text(ax,mat,norm,cmap,fmt='.1f'):
    for (i,j),v in np.ndenumerate(mat):
        rgb=cmap(norm(v))[:3];lum=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
        ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=8,
                color='white' if lum<.53 else P['ink'])

def fig02():
    X=pd.read_csv(IN/'parsed_values.csv');M=pd.read_csv(IN/'invalid_flags.csv')
    raw=pd.read_csv(IN/'raw_records.csv',keep_default_na=False)
    y=(raw['Class']=='Malicious').to_numpy(); assert len(y)==10023 and y.sum()==5555
    fig=plt.figure(figsize=(180*MM,108*MM));gs=fig.add_gridspec(1,2,width_ratios=[.95,1.15],wspace=.68,left=.10,right=.90,bottom=.15,top=.87)
    ax=fig.add_subplot(gs[0]); vals=[np.log1p(np.maximum(X.loc[y==c,'MetadataSize'].to_numpy(),0)) for c in [0,1]]
    vp=ax.violinplot(vals,showmedians=True,widths=.74)
    for b,c in zip(vp['bodies'],[P['sage'],P['lavender']]):
        b.set_facecolor(c);b.set_edgecolor(dark(c));b.set_alpha(.80);b.set_linewidth(.8)
    for k in ['cmedians','cmins','cmaxes','cbars']:vp[k].set_color(P['ink']);vp[k].set_linewidth(.75)
    rng=np.random.default_rng(3)
    for i,v in enumerate(vals,1):ax.scatter(rng.normal(i,.055,len(v)),v,s=1.6,alpha=.12,color=P['ink'],linewidth=0,rasterized=True)
    ax.set_xticks([1,2],['Benign\n$n$ = 4,468','Malicious\n$n$ = 5,555']);ax.set_xlim(.45,2.55)
    ax.set_ylabel('log(1 + metadata size)');grid(ax);label(ax,'a','Metadata size')
    ax=fig.add_subplot(gs[1]);feat=['Obj','Endobj','Stream','Endstream','JS','Javascript','OpenAction','Launch','EmbeddedFile','Header']
    mat=np.array([[M.loc[y==c,f+'_invalid'].mean()*100 for c in [0,1]] for f in feat])
    im=ax.imshow(mat,aspect='auto',cmap=CMAP,vmin=0,vmax=np.ceil(mat.max()/5)*5)
    ax.set_xticks([0,1],['Benign','Malicious']);ax.set_yticks(range(10),feat)
    ax.tick_params(length=0);[s.set_visible(False) for s in ax.spines.values()]
    ax.set_xticks(np.arange(-.5,2,1),minor=True);ax.set_yticks(np.arange(-.5,10,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.5);ax.tick_params(which='minor',length=0)
    heat_text(ax,mat,im.norm,CMAP);label(ax,'b','Invalid values (%)')
    cax=fig.add_axes([.92,.15,.017,.72]);fig.colorbar(im,cax=cax,ticks=[0,5,10,15,20]).ax.tick_params(labelsize=7,length=2)
    note(fig,'All records shown; numerical values and invalidity flags are parsed from the original dataset.')
    values['fig02_invalidity']=dict(features=feat,percentages=mat.tolist())
    save(fig,'fig02_data_reliability',180,'Class distributions and class-conditional invalidity; 10,023 actual records.')

def fig03(main):
    fig,axs=plt.subplots(1,3,figsize=(180*MM,131*MM),sharey=True)
    fig.subplots_adjust(left=.215,right=.98,bottom=.15,top=.91,wspace=.23)
    specs=[('F1','F1 (%)'),('TPR_at_1FPR','TPR at 1% FPR (%)'),('ECE10','ECE10 (%)')]
    yy=np.arange(len(MODEL_ORDER))[::-1];rng=np.random.default_rng(5);summary=[]
    for ax,(metric,title),mark in zip(axs,specs,'abc'):
        for yp,m in zip(yy,MODEL_ORDER):
            v=main.loc[main.Model==m,metric].to_numpy()*100;c,mk,ls=STYLE[m]
            assert len(v)==5
            if m=='R3PDF':ax.axhspan(yp-.43,yp+.43,color=P['lavender'],alpha=.25,zorder=0)
            ax.scatter(v,rng.normal(yp,.075,len(v)),s=11,color=c,alpha=.35,linewidth=0,zorder=2)
            ax.errorbar(v.mean(),yp,xerr=v.std(ddof=1),fmt=mk,ms=4.5,mec='white',mew=.65,color=c,capsize=2,lw=1.0,zorder=3)
            summary.append(dict(model=m,metric=metric,mean=float(v.mean()),sample_sd=float(v.std(ddof=1))))
        allv=main[metric].to_numpy()*100;span=max(np.ptp(allv),.1)
        ax.set_xlim(max(0,allv.min()-.09*span),allv.max()+.09*span)
        ax.set_ylim(-.7,len(yy)-.3);ax.set_xlabel(title);label(ax,mark,['Detection','Low-FPR detection','Calibration'][ord(mark)-97]);grid(ax,'x')
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.tick_params(axis='y',length=0)
    axs[0].set_yticks(yy,MODEL_ORDER,fontsize=7.7)
    for ax in axs[1:]:ax.tick_params(labelleft=False)
    note(fig,'Five split values per row; large markers and whiskers: mean ± sample SD (ddof = 1).',.045)
    values['fig03_summary']=summary
    save(fig,'fig03_main_splits',180,'All 14 models and five matched splits, with exact individual values and sample SD.')

def fig04(attack):
    fig,axs=plt.subplots(1,2,figsize=(180*MM,132*MM),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(left=.085,right=.97,top=.91,bottom=.24,wspace=.68)
    selected=['LightGBM','LightGBM+Donor','ExtraTrees','ExtraTrees+Donor','XGBoost','XGBoost+Donor','R3PDF']
    ax=axs[0]
    for m in selected:
        d=attack[attack.Model==m].groupby('Budget').Recall.agg(['mean','std'])*100;c,mk,ls=STYLE[m]
        ax.plot(d.index,d['mean'],marker=mk,ms=4,lw=1.8 if m=='R3PDF' else 1.2,ls=ls,color=c,label=m,zorder=4 if m=='R3PDF' else 3)
        ax.fill_between(d.index,d['mean']-d['std'],d['mean']+d['std'],alpha=.10,color=FILL[m],linewidth=0)
    ax.set_xlabel('Modified attributes, $k$');ax.set_ylabel('Malicious recall (%)');ax.set_xticks([0,2,4,8,12]);ax.set_xlim(-.35,12.35)
    ax.set_ylim(68,101);grid(ax);label(ax,'a','Attack trajectories')
    handles,labs=ax.get_legend_handles_labels()
    fig.legend(handles,labs,ncol=3,loc='lower center',bbox_to_anchor=(.5,.055),columnspacing=1.4,handlelength=2.4,fontsize=7.2)
    ax=axs[1];ordered=[m for m in MODEL_ORDER if m not in ['LR','MLP']][::-1]
    for i,m in enumerate(ordered):
        v=attack[(attack.Model==m)&(attack.Budget==12)].Recall.to_numpy()*100;c,mk,ls=STYLE[m]
        if m=='R3PDF':ax.axhspan(i-.43,i+.43,color=P['lavender'],alpha=.25,zorder=0)
        ax.hlines(i,v.min(),v.max(),color=c,lw=1,alpha=.55)
        ax.scatter(v,np.full(len(v),i),s=11,color=c,alpha=.40,linewidth=0)
        ax.scatter(v.mean(),i,s=30,marker=mk,color=c,edgecolors='white',linewidth=.6,zorder=4)
        ax.annotate(f'{v.mean():.1f}',(v.max(),i),xytext=(5,0),textcoords='offset points',ha='left',va='center',fontsize=7,color=c)
    ax.set_yticks(range(len(ordered)),ordered,fontsize=7.1);ax.tick_params(axis='y',length=0)
    ax.set_xlabel('Recall at $k=12$ (%)');ax.set_ylim(-.65,len(ordered)-.35)
    v=attack[attack.Budget==12].Recall.to_numpy()*100;ax.set_xlim(max(0,v.min()-3),min(102,v.max()+9));grid(ax,'x');label(ax,'b','All tested models')
    note(fig,'(a) Mean ± sample SD.  (b) Individual splits, split range, and mean; five splits per model.',.018)
    save(fig,'fig04_attack_trajectories',180,'Feature-space attack; all tested models remain visible, including stronger donor baselines.')

def fig05():
    z=np.load(IN/'predictions_223.npz');y=z['y'];fig,ax=plt.subplots(figsize=(120*MM,92*MM))
    fig.subplots_adjust(left=.15,right=.97,top=.89,bottom=.32)
    curves={}
    for m in ['LR','RF','LightGBM','Anchor','MLP','R3PDF']:
        p=z[m];conf=np.maximum(p,1-p);pred=p>=.5;cov=[];risk=[]
        for t in np.linspace(.5,.995,100):
            a=conf>=t;cov.append(a.mean()*100);risk.append(((pred!=y)&a).sum()/max(a.sum(),1)*100)
        c,mk,ls=STYLE[m];ax.plot(cov,risk,color=c,lw=1.6 if m=='R3PDF' else 1.1,ls=ls,marker=mk,ms=2.6,markevery=12,label=m)
        curves[m]=dict(coverage=cov,risk=risk)
    ax.set_xlim(30,101);ax.set_ylim(bottom=0);ax.set_xlabel('Accepted records (%)');ax.set_ylabel('Selective error (%)');grid(ax)
    label(ax,'a','Confidence-threshold operating curves')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.53,.075),ncol=3,columnspacing=1.7)
    note(fig,'Seed 223 · 2,005 test records · 100 confidence thresholds',.025)
    values['fig05_curves']=curves
    save(fig,'fig05_risk_calibration',120,'Confidence-threshold curves from saved probabilities; not a conformal-risk guarantee.')

def fig06(shift):
    piv=shift.pivot(index='Domain',columns='Model',values='F1')[['RF','LightGBM','R3PDF']]*100
    fig,ax=plt.subplots(figsize=(140*MM,99*MM));fig.subplots_adjust(left=.28,right=.84,top=.88,bottom=.17)
    im=ax.imshow(piv.to_numpy(),aspect='auto',cmap=CMAP,vmin=np.floor(piv.to_numpy().min()),vmax=100)
    n=shift.groupby('Domain').N.first();mr=shift.groupby('Domain').MaliciousRate.first()*100
    ax.set_xticks(range(3),piv.columns);ax.set_yticks(range(len(piv)),[f'Domain {d}\n$n$ = {n[d]:,} · {mr[d]:.0f}% malicious' for d in piv.index],fontsize=7.5)
    ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,len(piv),1),minor=True);ax.grid(which='minor',color='white',linewidth=2)
    ax.tick_params(which='both',length=0);[s.set_visible(False) for s in ax.spines.values()]
    heat_text(ax,piv.to_numpy(),im.norm,CMAP);label(ax,'a','Cluster-held-out domains')
    cax=fig.add_axes([.87,.17,.025,.71]);fig.colorbar(im,cax=cax,label='F1 (%)')
    note(fig,'Each cell is one held-out domain result; domains with fewer than 50 records are descriptive.',.027)
    values['fig06_values']=piv.to_dict()
    save(fig,'fig06_shift_mosaic',140,'All five domain tests, including small domains and class composition; sequential green scale.')

def fig07(noise):
    fig,axs=plt.subplots(1,2,figsize=(180*MM,94*MM));fig.subplots_adjust(left=.085,right=.97,top=.87,bottom=.25,wspace=.32)
    for ax,metric,mark,title in zip(axs,['F1','FPR'],'ab',['Detection quality','False-positive cost']):
        lows=[];highs=[]
        for m in ['LightGBM','R3PDF']:
            d=noise[noise.Model==m].groupby('NoiseRate')[metric].agg(['mean','std'])*100;c,mk,ls=STYLE[m]
            assert (noise[noise.Model==m].groupby('NoiseRate').size()==3).all()
            ax.plot(d.index*100,d['mean'],marker=mk,ms=4.5,lw=1.7,color=c,ls=ls,label=m)
            ax.fill_between(d.index*100,d['mean']-d['std'],d['mean']+d['std'],color=FILL[m],alpha=.18,linewidth=0)
            # Actual replicate values, placed at the measured noise levels.
            sub=noise[noise.Model==m];ax.scatter(sub.NoiseRate*100,sub[metric]*100,s=12,color=c,alpha=.35,linewidth=0,zorder=2)
            lows.extend((d['mean']-d['std']).tolist());highs.extend((d['mean']+d['std']).tolist())
        span=max(highs)-min(lows);ax.set_ylim(min(lows)-.12*span,max(highs)+.18*span)
        ax.set_xticks([0,5,10,20]);ax.set_xlim(-.8,20.8);ax.set_xlabel('Training-label flip rate (%)');ax.set_ylabel(f'{metric} (%)');grid(ax);label(ax,mark,title)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,.09),ncol=2,handlelength=3,columnspacing=3)
    note(fig,'Three recorded seeds per condition; points are actual runs, lines and bands are mean ± sample SD.',.025)
    values['fig07_seeds']=sorted(noise.Seed.unique().tolist())
    save(fig,'fig07_label_noise',180,'Original noise.csv records and protocol retained; no retraining or result substitution.')

def fig08(ab):
    metrics=['F1','FPR','Coverage','SelectiveRisk','AttackRecall12']
    variants=['Anchor only','No validity channel','No expert routing','No donor augmentation']
    d=ab.groupby('Variant')[metrics].mean();delta=(d.loc[variants]-d.loc['Full'])*100;delta[['FPR','SelectiveRisk']]*=-1
    fig,axs=plt.subplots(1,5,figsize=(180*MM,92*MM),sharey=True);fig.subplots_adjust(left=.16,right=.985,top=.80,bottom=.27,wspace=.32)
    yy=np.arange(4)[::-1];cols=[P['ink'],dark(P['sage']),dark(P['olive']),dark(P['lilac'])];marks=['P','o','s','D']
    titles=['F1\nchange','FPR\nreduction','Coverage\nchange','Risk\nreduction','Attack recall\nchange']
    for ax,metric,title,mark in zip(axs,metrics,titles,'abcde'):
        vals=delta[metric].to_numpy();span=max(np.abs(vals).max(),.06)
        for yp,v,c,mk in zip(yy,vals,cols,marks):
            ax.plot([0,v],[yp,yp],color=c,lw=1.4,alpha=.55)
            ax.scatter(v,yp,s=28,marker=mk,color=c,edgecolor='white',linewidth=.55,zorder=3)
            ax.annotate(f'{0 if abs(v)<.0005 else v:+.2f}',(v,yp),xytext=(0,8),textcoords='offset points',ha='center',va='bottom',fontsize=7,color=c)
        ax.axvline(0,color=P['muted'],lw=.7,ls=':');ax.set_xlim(-span*1.38,span*1.38);ax.set_ylim(-.45,3.70)
        ax.set_title(f'({mark})\n{title}',fontsize=8,fontweight='semibold',pad=8);ax.set_xlabel('pp');ax.tick_params(axis='y',length=0)
        ax.xaxis.set_major_locator(MaxNLocator(3));grid(ax,'x')
    axs[0].set_yticks(yy,['Anchor only','No validity','No routing','No donor'],fontsize=7.5)
    for ax in axs[1:]:ax.tick_params(labelleft=False)
    note(fig,'Variant − Full, with signs reversed for FPR and risk. Positive values favor the variant.\nMeans over five splits; horizontal scales differ across panels.',.055)
    values['fig08_delta_pp']=delta.to_dict()
    save(fig,'fig08_ablation_parallel',180,'All four component contrasts and five metrics, retaining both favorable and adverse changes.')

def main():
    main=pd.read_csv(IN/'all_main.csv');attack=pd.read_csv(IN/'all_attack.csv')
    for fn,args in [(fig02,()),(fig03,(main,)),(fig04,(attack,)),(fig05,()),
       (fig06,(pd.read_csv(IN/'shift.csv'),)),(fig07,(pd.read_csv(IN/'noise.csv'),)),
       (fig08,(pd.read_csv(IN/'ablation.csv'),))]:
        fn(*args);print(fn.__name__,flush=True)
    (ROOT/'palette_mapping.json').write_text(json.dumps(dict(original=P,derived_rule='dark(c) = 0.72*c + 0.28*ink in sRGB',
        methods={m:dict(line=c,fill=FILL[m],marker=mk,linestyle=ls) for m,(c,mk,ls) in STYLE.items()}),indent=2),encoding='utf-8')
    (QA/'data_figure_manifest.json').write_text(json.dumps(artifacts,indent=2),encoding='utf-8')
    (QA/'plotted_values.json').write_text(json.dumps(values,indent=2),encoding='utf-8')
    (QA/'input_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in IN.iterdir() if p.is_file()},indent=2),encoding='utf-8')
    print('Boundary issues:',{a['id']:a['text_outside_canvas'] for a in artifacts if a['text_outside_canvas']})
if __name__=='__main__':main()
