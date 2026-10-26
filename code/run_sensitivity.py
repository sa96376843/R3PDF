#!/usr/bin/env python3
"""Post-confirmatory diagnostic analyses; no model selection is performed here."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.model_selection import train_test_split
from run_experiments import (ROOT,OUT,SEEDS,CONSERVED,load_data,expand,fit_base,
    predict_base,fit_proposed,temperature_fit,nearest_donor_attack,model_metrics)

FROZEN={6:CONSERVED,3:['JS','Javascript','OpenAction'],0:[]}

def single_thread(model):
    model.clean_anchor.set_params(n_jobs=1)
    for expert in model.experts.values():expert.set_params(n_jobs=1)

def timed_call(fn,warmup=2,repeats=7):
    for _ in range(warmup):fn()
    times=[]
    for _ in range(repeats):
        t=time.perf_counter();fn();times.append(time.perf_counter()-t)
    return float(np.median(times)),float(np.std(times))

def main():
    _,X,M,y,_=load_data();cols=list(X.columns);idx=np.arange(len(y))
    attack_rows=[];gate_rows=[];latency_rows=[]
    for seed in SEEDS:
        print('sensitivity split',seed,flush=True)
        itr,ite=train_test_split(idx,test_size=.2,stratify=y,random_state=seed)
        ic,iva=train_test_split(itr,test_size=.25,stratify=y[itr],random_state=seed)
        Xtr,Xc,Xte=[X.iloc[q].reset_index(drop=True) for q in [ic,iva,ite]]
        Mtr,Mc,Mte=[M.iloc[q].reset_index(drop=True) for q in [ic,iva,ite]]
        ytr,yc,yte=y[ic],y[iva],y[ite]
        pm=fit_proposed(Xtr,Mtr,ytr,Xc,Mc,yc,seed)
        base=fit_base('LightGBM',expand(Xtr,Mtr,cols),ytr,seed)
        pc=predict_base(base,expand(Xc,Mc,cols));T=temperature_fit(yc,pc)
        clean_lgbm=expit(logit(np.clip(predict_base(base,expand(Xte,Mte,cols)),1e-6,1-1e-6))/T)
        clean_r3=pm.predict(Xte,Mte)
        attack_predictions={'y':yte,'index':ite,'LightGBM_clean':clean_lgbm,'R3PDF_clean':clean_r3}
        # Frozen-set sensitivity and aligned record-level attack predictions.
        for nf,frozen in FROZEN.items():
            Xa=nearest_donor_attack(Xtr,ytr,Xte,yte,12,seed,frozen=frozen);Ma=Mte.copy()
            pa=expit(logit(np.clip(predict_base(base,expand(Xa,Ma,cols)),1e-6,1-1e-6))/T)
            pr=pm.predict(Xa,Ma)
            if nf==6:
                attack_predictions['LightGBM_attack12']=pa;attack_predictions['R3PDF_attack12']=pr
            for name,p in [('LightGBM',pa),('R3PDF',pr)]:
                met=model_metrics(yte,p)
                attack_rows.append(dict(Seed=seed,FrozenCount=nf,FrozenFields=';'.join(frozen) if frozen else 'none',
                  Model=name,DonorPoolN=int((ytr==0).sum()),**met))
        np.savez_compressed(OUT/f'attack_predictions_{seed}.npz',**attack_predictions)
        Xa=nearest_donor_attack(Xtr,ytr,Xte,yte,12,seed);Ma=Mte.copy()
        # Gate diagnostics reuse the frozen fitted model and calibration data.
        for value in [.90,.95,.98,.99,1.0]:
            pm.rescue_gate=value;pm.veto_gate=.01
            met=model_metrics(yte,pm.predict(Xte,Mte));ar=model_metrics(yte,pm.predict(Xa,Ma))['Recall']
            gate_rows.append(dict(Seed=seed,Parameter='rescue',Value=value,AttackRecall12=ar,**met))
        for value in [0.0,.01,.05,.10]:
            pm.rescue_gate=.98;pm.veto_gate=value
            met=model_metrics(yte,pm.predict(Xte,Mte));ar=model_metrics(yte,pm.predict(Xa,Ma))['Recall']
            gate_rows.append(dict(Seed=seed,Parameter='veto',Value=value,AttackRecall12=ar,**met))
        pm.rescue_gate=.98;pm.veto_gate=.01
        # Whole-test-set, single-thread inference; OOF is training-only and not run here.
        anchor=fit_base('Anchor',expand(Xtr,Mtr,cols),ytr,seed)
        forest=fit_base('RF',expand(Xtr,Mtr,cols),ytr,seed)
        base[2].set_params(n_jobs=1);anchor[2].set_params(n_jobs=1);forest[2].set_params(n_jobs=1);single_thread(pm)
        for name,fn in [('LightGBM',lambda:predict_base(base,expand(Xte,Mte,cols))),
                        ('Anchor',lambda:predict_base(anchor,expand(Xte,Mte,cols))),
                        ('RF',lambda:predict_base(forest,expand(Xte,Mte,cols))),
                        ('R3PDF',lambda:pm.predict(Xte,Mte))]:
            seconds,sd=timed_call(fn)
            latency_rows.append(dict(Seed=seed,Model=name,Records=len(yte),Threads=1,
              BatchSeconds=seconds,BatchSecondsSD=sd,MillisecondsPer1000=seconds/len(yte)*1e6,
              RecordsPerSecond=len(yte)/seconds))
    pd.DataFrame(attack_rows).to_csv(OUT/'frozen_sensitivity.csv',index=False)
    pd.DataFrame(gate_rows).to_csv(OUT/'gate_sensitivity.csv',index=False)
    pd.DataFrame(latency_rows).to_csv(OUT/'inference_latency.csv',index=False)

if __name__=='__main__':main()
