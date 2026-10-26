#!/usr/bin/env python3
"""Additional model-family and augmentation-controlled comparisons.

All models use the same frozen confirmatory partitions, calibration protocol,
and feature-space attacks as the principal artifact. No raw PDF is executed.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_curve, roc_auc_score
from run_experiments import (OUT, SEEDS, load_data, expand, augment, lgbm,
    temperature_fit, conformal_q, selective, model_metrics, nearest_donor_attack)

MODELS = ["ExtraTrees", "HistGB", "SVM-RBF", "kNN", "XGBoost",
          "LightGBM+Donor", "ExtraTrees+Donor", "XGBoost+Donor"]


def security_metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    # sklearn returns monotone ROC coordinates; preserve vertical-step order.
    tpr01 = float(np.interp(.01, fpr, tpr))
    pauc01 = float(roc_auc_score(y, p, max_fpr=.01))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.
    for b in range(10):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return {"TPR_at_1FPR": tpr01, "PartialAUC_1FPR": pauc01, "ECE10": float(ece)}


def fit_model(name, X, y, seed):
    donor = name.endswith("+Donor")
    base = name.replace("+Donor", "")
    if base == "ExtraTrees":
        model = ExtraTreesClassifier(n_estimators=350, max_features=.75,
            min_samples_leaf=2, class_weight="balanced", n_jobs=4,
            random_state=seed).fit(X, y)
        return "raw", None, model
    if base == "HistGB":
        model = HistGradientBoostingClassifier(max_iter=250, learning_rate=.06,
            max_leaf_nodes=31, l2_regularization=.5, early_stopping=True,
            random_state=seed).fit(X, y)
        return "raw", None, model
    if base == "SVM-RBF":
        scaler = RobustScaler(); Z = scaler.fit_transform(X)
        model = SVC(C=3., kernel="rbf", gamma="scale", class_weight="balanced",
            probability=True, cache_size=1000, random_state=seed).fit(Z, y)
        return "scaled", scaler, model
    if base == "kNN":
        scaler = RobustScaler(); Z = scaler.fit_transform(X)
        model = KNeighborsClassifier(n_neighbors=15, weights="distance",
            metric="minkowski", n_jobs=4).fit(Z, y)
        return "scaled", scaler, model
    if base == "LightGBM":
        return "raw", None, lgbm(seed).fit(X, y)
    if base == "XGBoost":
        # Import only when this model is run so saved-result validation and
        # plotting do not require the optional training dependency.
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=350, learning_rate=.03, max_depth=6,
            subsample=.9, colsample_bytree=.85, reg_lambda=2.,
            min_child_weight=3., eval_metric="logloss", tree_method="hist",
            n_jobs=4, random_state=seed).fit(X, y)
        return "raw", None, model
    raise ValueError(name)


def predict_model(obj, X):
    _, scaler, model = obj
    Z = scaler.transform(X) if scaler is not None else X
    return model.predict_proba(Z)[:, 1]


def set_single_thread(obj):
    _, _, model = obj
    if hasattr(model, "n_jobs"):
        try: model.n_jobs = 1
        except Exception: pass
    if hasattr(model, "set_params"):
        try: model.set_params(n_jobs=1)
        except (ValueError, TypeError): pass


def timed_inference(fn, warmup=2, repeats=5):
    for _ in range(warmup): fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter(); fn(); values.append(time.perf_counter() - start)
    return float(np.median(values)), float(np.std(values))


def main():
    _, X, M, y, _ = load_data(); cols = list(X.columns); indices = np.arange(len(y))
    clean_rows, attack_rows, latency_rows = [], [], []
    for seed in SEEDS:
        print("extended split", seed, flush=True)
        itr, ite = train_test_split(indices, test_size=.2, stratify=y, random_state=seed)
        ic, iva = train_test_split(itr, test_size=.25, stratify=y[itr], random_state=seed)
        Xtr, Xc, Xte = [X.iloc[q].reset_index(drop=True) for q in [ic, iva, ite]]
        Mtr, Mc, Mte = [M.iloc[q].reset_index(drop=True) for q in [ic, iva, ite]]
        ytr, yc, yte = y[ic], y[iva], y[ite]
        Xaug, Maug, yaug = augment(Xtr, ytr, Mtr, seed)
        saved = {"y": yte, "index": ite}
        for name in MODELS:
            donor = name.endswith("+Donor")
            train_x, train_m, train_y = (Xaug, Maug, yaug) if donor else (Xtr, Mtr, ytr)
            start = time.perf_counter()
            obj = fit_model(name, expand(train_x, train_m, cols), train_y, seed)
            train_seconds = time.perf_counter() - start
            pc_raw = predict_model(obj, expand(Xc, Mc, cols))
            temperature = temperature_fit(yc, pc_raw)
            pc = expit(logit(np.clip(pc_raw, 1e-6, 1-1e-6)) / temperature)
            p = expit(logit(np.clip(predict_model(obj, expand(Xte, Mte, cols)), 1e-6, 1-1e-6)) / temperature)
            q = conformal_q(yc, pc)
            metrics = model_metrics(yte, p); metrics.update(selective(yte, p, q)); metrics.update(security_metrics(yte, p))
            clean_rows.append(dict(Seed=seed, Model=name, TrainSeconds=train_seconds,
                Temperature=temperature, DecisionThreshold=.5, DonorAugmented=donor, **metrics))
            saved[name] = p
            for k in [0, 2, 4, 8, 12]:
                Xa = nearest_donor_attack(Xtr, ytr, Xte, yte, k, seed) if k else Xte
                pa = p if k == 0 else expit(logit(np.clip(
                    predict_model(obj, expand(Xa, Mte, cols)), 1e-6, 1-1e-6)) / temperature)
                met = model_metrics(yte, pa)
                attack_rows.append(dict(Seed=seed, Budget=k, Model=name,
                    Evasion=1-met["Recall"], **met))
            set_single_thread(obj)
            seconds, sd = timed_inference(lambda: predict_model(obj, expand(Xte, Mte, cols)))
            latency_rows.append(dict(Seed=seed, Model=name, Records=len(yte), Threads=1,
                BatchSeconds=seconds, BatchSecondsSD=sd,
                MillisecondsPer1000=seconds/len(yte)*1e6, RecordsPerSecond=len(yte)/seconds))
        np.savez_compressed(OUT / f"extended_predictions_{seed}.npz", **saved)
    pd.DataFrame(clean_rows).to_csv(OUT / "extended_main.csv", index=False)
    pd.DataFrame(attack_rows).to_csv(OUT / "extended_attack.csv", index=False)
    pd.DataFrame(latency_rows).to_csv(OUT / "extended_inference_latency.csv", index=False)
    old_latency = pd.read_csv(OUT / "inference_latency.csv")
    pd.concat([old_latency, pd.DataFrame(latency_rows)], ignore_index=True, sort=False).to_csv(
        OUT / "all_inference_latency.csv", index=False)

    # Add the new security metrics to the existing principal outputs without rerunning them.
    old_clean = pd.read_csv(OUT / "main.csv")
    old_clean["DonorAugmented"] = old_clean.Model.eq("R3PDF")
    additions = {m: {k: [] for k in ["TPR_at_1FPR", "PartialAUC_1FPR", "ECE10"]} for m in old_clean.Model.unique()}
    for seed in SEEDS:
        z = np.load(OUT / f"predictions_{seed}.npz"); labels = z["y"]
        for model in additions:
            for key, value in security_metrics(labels, z[model]).items(): additions[model][key].append(value)
    for model, values in additions.items():
        for key, sequence in values.items():
            mapping = dict(zip(SEEDS, sequence))
            old_clean.loc[old_clean.Model == model, key] = old_clean.loc[old_clean.Model == model, "Seed"].map(mapping)
    old_attack = pd.read_csv(OUT / "attack.csv")
    new_attack = pd.DataFrame(attack_rows)
    # Attack tables use threshold metrics; clean-only security metrics are not
    # propagated as artificial missing cells into the legacy attack artifact.
    common_attack = [c for c in old_attack.columns if c in new_attack.columns]
    combined_clean = pd.concat([old_clean, pd.DataFrame(clean_rows)], ignore_index=True, sort=False)
    combined_attack = pd.concat([old_attack[common_attack], new_attack[common_attack]], ignore_index=True, sort=False)
    combined_clean.to_csv(OUT / "all_main.csv", index=False)
    combined_attack.to_csv(OUT / "all_attack.csv", index=False)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["extended_comparisons"] = {
        "models": MODELS, "clean_model_count": 14, "attack_model_count": 12,
        "metrics": ["TPR_at_1FPR", "PartialAUC_1FPR", "ECE10"],
        "protocol": "Post-confirmatory matched controls on the same five frozen splits; no R3PDF retuning.",
        "timing_repeats_added_models": 5}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(pd.DataFrame(clean_rows).groupby("Model")[["F1", "FPR", "TPR_at_1FPR", "ECE10"]].mean(), flush=True)

if __name__ == "__main__":
    main()
