#!/usr/bin/env python3
"""R3PDF reproducible experiments on CIC-Evasive-PDFMal2022.
No raw malware is executed. Attacks are feature-space stress tests only.
"""
from pathlib import Path
import json, time, warnings, hashlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, brier_score_loss)
from sklearn.neighbors import NearestNeighbors
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/PDFMalware2022.parquet'
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
# Final confirmatory splits frozen after development on ten other partitions.
# No candidate, gate, or seed was selected using these five partitions.
SEEDS=[223,239,269,293,317]
CONSERVED=['JS','Javascript','AA','OpenAction','Launch','EmbeddedFile']
GROUPS={
 'Metadata':['PdfSize','MetadataSize','Pages','TitleCharacters','isEncrypted','EmbeddedFiles','Images','Text','Header'],
 'Structure':['XrefLength','Obj','Endobj','Stream','Endstream','Xref','Trailer','StartXref','PageNo','Encrypt','ObjStm','Colors','Acroform','JBIG2Decode','RichMedia','XFA'],
 'Action':CONSERVED
}

def parse_value(v, header=False):
    if pd.isna(v): return np.nan,1
    s=str(v).strip()
    if s.lower()=='yes': return 1.,0
    if s.lower() in ('no','unclear'): return (0. if s.lower()=='no' else -1.),(s.lower()=='unclear')
    if header:
        import re
        m=re.search(r'%PDF-(\d+(?:\.\d+)?)$',s)
        return (float(m.group(1)),0) if m else (-1.,1)
    import re
    m=re.match(r'^(-?\d+(?:\.\d+)?)',s)
    if not m: return -2.,1
    x=float(m.group(1)); malformed=int(('(' in s) or x<0)
    return x,malformed

def load_data():
    d=pd.read_parquet(DATA)
    names=d['FileName'].astype(str)
    y=(d['Class'].astype(str)=='Malicious').astype(int).values
    cols=[c for c in d.columns if c not in ['FileName','Class']]
    X=np.zeros((len(d),len(cols))); M=np.zeros_like(X)
    for j,c in enumerate(cols):
        for i,v in enumerate(d[c]): X[i,j],M[i,j]=parse_value(v,c=='Header')
    X=pd.DataFrame(X,columns=cols); M=pd.DataFrame(M,columns=[c+'_invalid' for c in cols])
    return names,X,M,y,d

def expand(X,M,cols,groups=None):
    if groups is None: groups=list(cols)
    return np.column_stack([X[groups].values,M[[c+'_invalid' for c in groups]].values])

def lgbm(seed=17):
    return LGBMClassifier(n_estimators=180,learning_rate=.045,num_leaves=23,max_depth=6,
        subsample=.9,colsample_bytree=.85,reg_lambda=2.,min_child_samples=15,
        random_state=seed,n_jobs=4,verbosity=-1)

def anchor_lgbm(seed=17):
    return LGBMClassifier(n_estimators=350,learning_rate=.03,num_leaves=31,max_depth=7,
        subsample=.9,colsample_bytree=.85,reg_lambda=2.,min_child_samples=10,
        random_state=seed,n_jobs=4,verbosity=-1)

def model_metrics(y,p,threshold=.5):
    z=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,z),Precision=precision_score(y,z,zero_division=0),
      Recall=recall_score(y,z,zero_division=0),F1=f1_score(y,z,zero_division=0),
      FPR=fp/(fp+tn),AUC=roc_auc_score(y,p),Brier=brier_score_loss(y,p),
      TP=int(tp),TN=int(tn),FP=int(fp),FN=int(fn))

def temperature_fit(y,p):
    eps=1e-6; z=logit(np.clip(p,eps,1-eps))
    best=(1e9,1.)
    for T in np.linspace(.35,3.5,127):
        pc=expit(z/T); loss=-np.mean(y*np.log(np.clip(pc,eps,1))+(1-y)*np.log(np.clip(1-pc,eps,1)))
        if loss<best[0]: best=(loss,T)
    return best[1]

def conformal_q(y,p):
    s=1-np.where(y==1,p,1-p); n=len(s)
    return float(np.quantile(s,min(1.,np.ceil((n+1)*.9)/n),method='higher'))

def selective(y,p,q):
    scores=np.column_stack([1-p,p]); sets=scores<=q; sizes=sets.sum(1)
    accepted=sizes==1; pred=sets.argmin(1)
    risk=((pred!=y)&accepted).sum()/max(1,accepted.sum())
    return dict(Coverage=float(accepted.mean()),SelectiveRisk=float(risk),
                Rejection=float(1-accepted.mean()),Accepted=int(accepted.sum()),
                AverageSetSize=float(sizes.mean()),EmptySetRate=float((sizes==0).mean()),
                DoubleSetRate=float((sizes==2).mean()))

def fit_base(name,Xtr,ytr,seed):
    if name=='LR':
        sc=StandardScaler(); Z=sc.fit_transform(Xtr)
        m=LogisticRegression(C=.5,max_iter=1500,class_weight='balanced',random_state=seed).fit(Z,ytr)
        return ('scaled',sc,m)
    if name=='RF':
        m=RandomForestClassifier(n_estimators=350,max_features=.75,min_samples_leaf=2,
              class_weight='balanced_subsample',n_jobs=4,random_state=seed).fit(Xtr,ytr)
        return ('raw',None,m)
    if name=='MLP':
        sc=RobustScaler();Z=sc.fit_transform(Xtr)
        m=MLPClassifier(hidden_layer_sizes=(64,24),alpha=.01,max_iter=300,early_stopping=True,
              random_state=seed).fit(Z,ytr)
        return ('scaled',sc,m)
    if name=='Anchor':
        m=anchor_lgbm(seed).fit(Xtr,ytr);return ('raw',None,m)
    m=lgbm(seed).fit(Xtr,ytr);return ('raw',None,m)

def predict_base(obj,X):
    kind,sc,m=obj;Z=sc.transform(X) if sc is not None else X
    return m.predict_proba(Z)[:,1]

def augment(X,y,M,seed,strength=4):
    """Nearest-donor training augmentation; conserved action features are frozen."""
    rng=np.random.default_rng(seed); cols=list(X.columns)
    mutable=[c for c in cols if c not in CONSERVED]
    mal=np.where(y==1)[0]; ben=np.where(y==0)[0]
    if not len(mal) or not len(ben): return X.copy(),M.copy(),y.copy()
    sc=RobustScaler().fit(X.iloc[ben][mutable])
    A=sc.transform(X.iloc[mal][mutable]);B=sc.transform(X.iloc[ben][mutable])
    nn=NearestNeighbors(n_neighbors=min(5,len(ben))).fit(B)
    _,ind=nn.kneighbors(A)
    Xa=X.iloc[mal].copy().reset_index(drop=True);Ma=M.iloc[mal].copy().reset_index(drop=True)
    for i in range(len(mal)):
        donor=X.iloc[ben[ind[i,rng.integers(ind.shape[1])]]]
        candidates=[c for c in mutable if donor[c]!=Xa.loc[i,c]]
        if candidates:
            chosen=rng.choice(candidates,size=min(strength,len(candidates)),replace=False)
            for c in chosen:
                Xa.loc[i,c]=donor[c];Ma.loc[i,c+'_invalid']=0
    X2=pd.concat([X,Xa],ignore_index=True);M2=pd.concat([M,Ma],ignore_index=True)
    return X2,M2,np.r_[y,np.ones(len(Xa),dtype=int)]

class R3PDF:
    def __init__(self,seed=17,mask=True,route=True,robust=True,clean=True,anchor=True,robust_weight=.05,rescue_gate=.98,veto_gate=.01):
        self.seed=seed;self.mask=mask;self.route=route;self.robust=robust;self.clean=clean
        self.anchor=anchor;self.robust_weight=robust_weight
        self.rescue_gate=rescue_gate;self.veto_gate=veto_gate
    def _mat(self,X,M,g=None):
        cols=g or list(X.columns)
        A=X[cols].values
        if self.mask:A=np.column_stack([A,M[[c+'_invalid' for c in cols]].values])
        return A
    def fit(self,X,M,y):
        self.cols=list(X.columns)
        # A higher-capacity full-feature anchor preserves clean joint interactions.
        self.clean_anchor=anchor_lgbm(self.seed).fit(self._mat(X,M),y) if self.anchor else None
        if self.robust:X,M,y=augment(X,y,M,self.seed)
        self.groups=GROUPS if self.route else {'Full':self.cols}
        self.experts={}
        oof=np.zeros((len(y),len(self.groups)))
        skf=StratifiedKFold(4,shuffle=True,random_state=self.seed)
        for g,cols in self.groups.items():
            Z=self._mat(X,M,cols);j=list(self.groups).index(g)
            for tr,va in skf.split(Z,y):
                m=lgbm(self.seed).fit(Z[tr],y[tr]);oof[va,j]=m.predict_proba(Z[va])[:,1]
            self.experts[g]=lgbm(self.seed).fit(Z,y)
        rel=M.values.mean(1)
        incons=np.abs(X['Obj'].values-X['Endobj'].values)
        meta=np.column_stack([oof,rel,incons])
        self.meta_sc=StandardScaler();meta=self.meta_sc.fit_transform(meta)
        self.meta=LogisticRegression(C=.5,max_iter=1000).fit(meta,y)
        return self
    def _branch_raw(self,X,M):
        ps=[]
        for g,cols in self.groups.items():ps.append(self.experts[g].predict_proba(self._mat(X,M,cols))[:,1])
        meta=np.column_stack(ps+[M.values.mean(1),np.abs(X['Obj'].values-X['Endobj'].values)])
        pr=self.meta.predict_proba(self.meta_sc.transform(meta))[:,1]
        pa=self.clean_anchor.predict_proba(self._mat(X,M))[:,1] if self.anchor else None
        return pa,pr
    @staticmethod
    def _temperature(p,T):
        return expit(logit(np.clip(p,1e-6,1-1e-6))/T)
    def _combine(self,pa,pr):
        pr=self._temperature(pr,self.Tr)
        if not self.anchor:return pr
        pa=self._temperature(pa,self.Ta);w=self.robust_weight
        p=expit((1-w)*logit(np.clip(pa,1e-6,1-1e-6))+w*logit(np.clip(pr,1e-6,1-1e-6)))
        # Only high-confidence router evidence can override the clean anchor.
        rescue=(pa<.5)&(pr>self.rescue_gate)
        veto=(pa>=.5)&(pr<self.veto_gate)
        p[rescue]=pr[rescue];p[veto]=pr[veto]
        return p
    def predict_raw(self,X,M):
        pa,pr=self._branch_raw(X,M)
        if not hasattr(self,'Tr'):self.Ta=self.Tr=1.
        return self._combine(pa,pr)
    def calibrate(self,X,M,y):
        pa,pr=self._branch_raw(X,M)
        self.Ta=temperature_fit(y,pa) if self.anchor else 1.
        self.Tr=temperature_fit(y,pr);self.T=1.
        p=self._combine(pa,pr);self.threshold=.5
        self.q=conformal_q(y,p);return self
    def predict(self,X,M):
        pa,pr=self._branch_raw(X,M);return self._combine(pa,pr)

def fit_proposed(X,M,y,Xc,Mc,yc,seed,**kw):
    m=R3PDF(seed,**kw).fit(X,M,y).calibrate(Xc,Mc,yc);return m

def decision_threshold(model=None):
    return float(getattr(model,'threshold',.5))

def nearest_donor_attack(Xtr,ytr,Xte,yte,k,seed,frozen=None):
    rng=np.random.default_rng(seed);cols=list(Xtr.columns)
    frozen=CONSERVED if frozen is None else list(frozen)
    mutable=[c for c in cols if c not in frozen]
    ben=Xtr.loc[ytr==0];mal_idx=np.where(yte==1)[0];Xa=Xte.copy()
    sc=RobustScaler().fit(ben[mutable]);B=sc.transform(ben[mutable]);A=sc.transform(Xte.iloc[mal_idx][mutable])
    nn=NearestNeighbors(n_neighbors=1).fit(B);_,ind=nn.kneighbors(A)
    effect={c:abs(Xtr.loc[ytr==1,c].median()-Xtr.loc[ytr==0,c].median())/(Xtr[c].std()+1e-6) for c in mutable}
    ranked=sorted(mutable,key=lambda c:effect[c],reverse=True)
    for row,i in enumerate(mal_idx):
        donor=ben.iloc[ind[row,0]]
        chosen=[c for c in ranked if donor[c]!=Xa.iloc[i][c]][:k]
        for c in chosen:Xa.iat[i,cols.index(c)]=donor[c]
    return Xa

def one_split(seed):
    names,X,M,y,raw=load_data();idx=np.arange(len(y))
    itr,ite=train_test_split(idx,test_size=.2,stratify=y,random_state=seed)
    ic,iva=train_test_split(itr,test_size=.25,stratify=y[itr],random_state=seed)
    Xtr,Xc,Xte=X.iloc[ic].reset_index(drop=True),X.iloc[iva].reset_index(drop=True),X.iloc[ite].reset_index(drop=True)
    Mtr,Mc,Mte=M.iloc[ic].reset_index(drop=True),M.iloc[iva].reset_index(drop=True),M.iloc[ite].reset_index(drop=True)
    ytr,yc,yte=y[ic],y[iva],y[ite]
    models={};times={};probs={};cals={}
    for name in ['LR','RF','LightGBM','Anchor','MLP']:
        t=time.perf_counter();obj=fit_base(name,expand(Xtr,Mtr,list(X.columns)),ytr,seed);times[name]=time.perf_counter()-t
        pc=predict_base(obj,expand(Xc,Mc,list(X.columns)));T=temperature_fit(yc,pc)
        p=expit(logit(np.clip(predict_base(obj,expand(Xte,Mte,list(X.columns))),1e-6,1-1e-6))/T)
        models[name]=obj;cals[name]=(T,conformal_q(yc,expit(logit(np.clip(pc,1e-6,1-1e-6))/T)));probs[name]=p
    t=time.perf_counter();pm=fit_proposed(Xtr,Mtr,ytr,Xc,Mc,yc,seed);times['R3PDF']=time.perf_counter()-t
    probs['R3PDF']=pm.predict(Xte,Mte);cals['R3PDF']=(pm.T,pm.q)
    rows=[]
    for name,p in probs.items():
        threshold=decision_threshold(pm) if name=='R3PDF' else .5
        r=model_metrics(yte,p,threshold);r.update(selective(yte,p,cals[name][1]));r.update(Seed=seed,Model=name,TrainSeconds=times[name],Temperature=cals[name][0],DecisionThreshold=threshold);rows.append(r)
    # Feature-space nearest-donor mimicry, immutable action fields.
    attack=[]
    for k in [0,2,4,8,12]:
        Xa=nearest_donor_attack(Xtr,ytr,Xte,yte,k,seed) if k else Xte
        Ma=Mte.copy() # conservative: validity channel is unchanged in feature-space stress test
        for name in ['RF','LightGBM','Anchor','R3PDF']:
            p=probs[name] if name=='R3PDF' and k==0 else None
            if p is None:
                if name=='R3PDF':p=pm.predict(Xa,Ma)
                else:p=predict_base(models[name],expand(Xa,Ma,list(X.columns)))
                p=expit(logit(np.clip(p,1e-6,1-1e-6))/cals[name][0])
            threshold=decision_threshold(pm) if name=='R3PDF' else .5
            met=model_metrics(yte,p,threshold);attack.append(dict(Seed=seed,Budget=k,Model=name,**met,
              Evasion=1-met['Recall'],ASR_all=((p<threshold)&(yte==1)).sum()/(yte==1).sum()))
    np.savez_compressed(OUT/f'predictions_{seed}.npz',y=yte,index=ite,**{name:probs[name] for name in probs})
    # Ablations include the specified attack, so clean and sensitivity effects are visible together.
    ab=[];Xa12=nearest_donor_attack(Xtr,ytr,Xte,yte,12,seed);Ma12=Mte.copy()
    anchor_met=model_metrics(yte,probs['Anchor']);anchor_met.update(selective(yte,probs['Anchor'],cals['Anchor'][1]))
    pa=predict_base(models['Anchor'],expand(Xa12,Ma12,list(X.columns)))
    pa=expit(logit(np.clip(pa,1e-6,1-1e-6))/cals['Anchor'][0])
    anchor_met['AttackRecall12']=model_metrics(yte,pa)['Recall']
    ab.append(dict(Seed=seed,Variant='Anchor only',DecisionThreshold=.5,**anchor_met))
    configs={'Full':{},'No validity channel':{'mask':False},'No expert routing':{'route':False},'No donor augmentation':{'robust':False}}
    for name,kw in configs.items():
        m=pm if name=='Full' else fit_proposed(Xtr,Mtr,ytr,Xc,Mc,yc,seed,**kw)
        p=m.predict(Xte,Mte);met=model_metrics(yte,p,decision_threshold(m));met.update(selective(yte,p,m.q))
        met['AttackRecall12']=model_metrics(yte,m.predict(Xa12,Ma12),decision_threshold(m))['Recall']
        ab.append(dict(Seed=seed,Variant=name,DecisionThreshold=decision_threshold(m),**met))
    return rows,attack,ab,(Xtr,Mtr,ytr,Xc,Mc,yc,Xte,Mte,yte,pm)

def shift_experiment():
    names,X,M,y,raw=load_data();cols=list(X.columns)
    Z=RobustScaler().fit_transform(X)
    # Cluster within each class so that every held-out domain contains both classes.
    domains=np.zeros(len(y),dtype=int)
    for cls in [0,1]:
        ii=np.where(y==cls)[0]
        domains[ii]=KMeans(5,random_state=42+cls,n_init=20).fit_predict(Z[ii])
    rows=[]
    for d in range(5):
        ite=np.where(domains==d)[0];ir=np.where(domains!=d)[0]
        ic,itr=train_test_split(ir,test_size=.75,stratify=y[ir],random_state=100+d)
        Xtr,Xc,Xte=[X.iloc[q].reset_index(drop=True) for q in [itr,ic,ite]]
        Mtr,Mc,Mte=[M.iloc[q].reset_index(drop=True) for q in [itr,ic,ite]];ytr,yc,yte=y[itr],y[ic],y[ite]
        for name in ['RF','LightGBM','R3PDF']:
            if name=='R3PDF':
                m=fit_proposed(Xtr,Mtr,ytr,Xc,Mc,yc,100+d);p=m.predict(Xte,Mte)
                pcal=m.predict(Xc,Mc);q=m.q;threshold=decision_threshold(m)
            else:
                obj=fit_base(name,expand(Xtr,Mtr,cols),ytr,100+d);pc=predict_base(obj,expand(Xc,Mc,cols));T=temperature_fit(yc,pc)
                pcal=expit(logit(np.clip(pc,1e-6,1-1e-6))/T);q=conformal_q(yc,pcal);threshold=.5
                p=expit(logit(np.clip(predict_base(obj,expand(Xte,Mte,cols)),1e-6,1-1e-6))/T)
            cal_cov=selective(yc,pcal,q)['Coverage'];triage=selective(yte,p,q)
            rows.append(dict(Domain=d,Model=name,N=len(ite),MaliciousRate=yte.mean(),
              CalibrationCoverage=cal_cov,CoverageGap=abs(triage['Coverage']-cal_cov),
              **model_metrics(yte,p,threshold),**triage))
    pd.DataFrame(rows).to_csv(OUT/'shift.csv',index=False)

def noise_experiment():
    names,X,M,y,raw=load_data();cols=list(X.columns);rows=[]
    for seed in SEEDS[:3]:
        idx=np.arange(len(y));itr,ite=train_test_split(idx,test_size=.2,stratify=y,random_state=seed)
        ic,itr=train_test_split(itr,test_size=.25,stratify=y[itr],random_state=seed)
        Xtr,Xc,Xte=[X.iloc[q].reset_index(drop=True) for q in [itr,ic,ite]];Mtr,Mc,Mte=[M.iloc[q].reset_index(drop=True) for q in [itr,ic,ite]];yc,yte=y[ic],y[ite]
        for rate in [0,.05,.10,.20]:
            rng=np.random.default_rng(seed+int(rate*1000));yn=y[itr].copy();flip=rng.choice(len(yn),int(rate*len(yn)),replace=False);yn[flip]=1-yn[flip]
            for name in ['LightGBM','R3PDF']:
                if name=='R3PDF':m=fit_proposed(Xtr,Mtr,yn,Xc,Mc,yc,seed);p=m.predict(Xte,Mte)
                else:
                    obj=fit_base(name,expand(Xtr,Mtr,cols),yn,seed);pc=predict_base(obj,expand(Xc,Mc,cols));T=temperature_fit(yc,pc)
                    p=expit(logit(np.clip(predict_base(obj,expand(Xte,Mte,cols)),1e-6,1-1e-6))/T)
                threshold=decision_threshold(m) if name=='R3PDF' else .5
                rows.append(dict(Seed=seed,NoiseRate=rate,Model=name,**model_metrics(yte,p,threshold)))
    pd.DataFrame(rows).to_csv(OUT/'noise.csv',index=False)

def noise_diagnostics():
    """Audit which original classes enter donor pools and positive augmentation after flips."""
    _,_,_,y,_=load_data();rows=[];idx=np.arange(len(y))
    for seed in SEEDS[:3]:
        itr,ite=train_test_split(idx,test_size=.2,stratify=y,random_state=seed)
        ic,itr=train_test_split(itr,test_size=.25,stratify=y[itr],random_state=seed)
        for rate in [0,.05,.10,.20]:
            rng=np.random.default_rng(seed+int(rate*1000));yn=y[itr].copy()
            flip=rng.choice(len(yn),int(rate*len(yn)),replace=False);yn[flip]=1-yn[flip]
            original=y[itr];donor_original=original[yn==0];aug_original=original[yn==1]
            rows.append(dict(Seed=seed,NoiseRate=rate,TrainingN=len(itr),
              OriginalMaliciousToBenign=int(((original==1)&(yn==0)).sum()),
              OriginalBenignToMalicious=int(((original==0)&(yn==1)).sum()),
              DonorPoolN=len(donor_original),DonorPoolOriginalMalicious=int((donor_original==1).sum()),
              PositiveAugmentationN=len(aug_original),PositiveAugmentationOriginalBenign=int((aug_original==0).sum())))
    pd.DataFrame(rows).to_csv(OUT/'noise_diagnostics.csv',index=False)

def main():
    allr,alla,allab=[],[],[]
    for s in SEEDS:
        print('split',s,flush=True);r,a,ab,_=one_split(s);allr+=r;alla+=a;allab+=ab
    pd.DataFrame(allr).to_csv(OUT/'main.csv',index=False);pd.DataFrame(alla).to_csv(OUT/'attack.csv',index=False);pd.DataFrame(allab).to_csv(OUT/'ablation.csv',index=False)
    print('shift',flush=True);shift_experiment();print('noise',flush=True);noise_experiment();noise_diagnostics()
    manifest={'dataset':str(DATA.relative_to(ROOT)),'sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),
      'development_seeds':[17,31,47,73,101,113,137,163,191,211],'seeds':SEEDS,
      'records':10023,'features':31,'conserved':CONSERVED,'groups':GROUPS,
      'fusion':{'router_logit_weight':.05,'rescue_gate':.98,'veto_gate':.01,'decision_threshold':.5},
      'anchor':{'n_estimators':350,'learning_rate':.03,'num_leaves':31,'max_depth':7,'min_child_samples':10},
      'attack_scope':'Feature-space nearest-donor reverse mimicry; no claim of executable problem-space malware.',
      'shift_scope':'Unsupervised cluster-held-out distribution shift; not a temporal drift evaluation.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(pd.DataFrame(allr).groupby('Model')[['Accuracy','F1','AUC','FPR','Coverage','SelectiveRisk']].mean())
    print(pd.DataFrame(alla).groupby(['Model','Budget'])[['Recall','Evasion']].mean())
if __name__=='__main__':main()
