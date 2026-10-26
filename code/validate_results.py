#!/usr/bin/env python3
"""Validate artifact inventories and sensitivity/main-protocol alignment."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_experiments import OUT, SEEDS

EXPECTED_ROWS = {
    "main.csv": 30,
    "attack.csv": 100,
    "ablation.csv": 25,
    "shift.csv": 15,
    "noise.csv": 24,
    "noise_diagnostics.csv": 12,
    "frozen_sensitivity.csv": 30,
    "gate_sensitivity.csv": 45,
    "inference_latency.csv": 20,
    "extended_main.csv": 40,
    "extended_attack.csv": 200,
    "extended_inference_latency.csv": 40,
    "all_main.csv": 70,
    "all_attack.csv": 300,
    "all_inference_latency.csv": 60,
}


def main():
    frames = {}
    for name, expected in EXPECTED_ROWS.items():
        frame = pd.read_csv(OUT / name)
        assert len(frame) == expected, (name, frame.shape)
        assert not frame.isna().any().any(), f"Missing values in {name}"
        frames[name] = frame

    attack = frames["attack.csv"]
    clean = frames["main.csv"]
    frozen = frames["frozen_sensitivity.csv"]
    gates = frames["gate_sensitivity.csv"]

    for model in ["LightGBM", "R3PDF"]:
        observed = frozen[(frozen.Model == model) & (frozen.FrozenCount == 6)].sort_values("Seed").Recall.to_numpy()
        reference = attack[(attack.Model == model) & (attack.Budget == 12)].sort_values("Seed").Recall.to_numpy()
        assert np.allclose(observed, reference, atol=1e-12), (model, observed, reference)

    for seed in SEEDS:
        aligned = np.load(OUT / f"attack_predictions_{seed}.npz")
        reference = np.load(OUT / f"predictions_{seed}.npz")
        assert np.array_equal(aligned["index"], reference["index"])
        assert np.array_equal(aligned["y"], reference["y"])
        for model in ["LightGBM", "R3PDF"]:
            assert np.allclose(aligned[f"{model}_clean"], reference[model], atol=1e-12)
            probabilities = aligned[f"{model}_attack12"]
            labels = aligned["y"]
            observed = ((probabilities >= 0.5) & (labels == 1)).sum() / (labels == 1).sum()
            expected = attack[(attack.Seed == seed) & (attack.Model == model) & (attack.Budget == 12)].Recall.iloc[0]
            assert np.isclose(observed, expected, atol=1e-12)

        gate = gates[(gates.Seed == seed) & (gates.Parameter == "rescue") & np.isclose(gates.Value, 0.98)].iloc[0]
        principal = clean[(clean.Seed == seed) & (clean.Model == "R3PDF")].iloc[0]
        for metric in ["Accuracy", "F1", "FPR", "Brier", "Precision", "Recall"]:
            assert np.isclose(gate[metric], principal[metric], atol=1e-12), (seed, metric)

    from run_extended_comparisons import MODELS, security_metrics
    extended = frames["extended_main.csv"]
    combined = frames["all_main.csv"]
    assert set(extended.Model) == set(MODELS)
    assert set(combined.Model) == set(clean.Model) | set(MODELS)
    assert extended.DonorAugmented.sum() == 15
    assert combined.DonorAugmented.sum() == 20
    for seed in SEEDS:
        z = np.load(OUT / f"extended_predictions_{seed}.npz")
        reference = np.load(OUT / f"predictions_{seed}.npz")
        assert np.array_equal(z["index"], reference["index"])
        assert np.array_equal(z["y"], reference["y"])
        for model in MODELS:
            row = extended[(extended.Seed == seed) & (extended.Model == model)].iloc[0]
            observed = security_metrics(z["y"], z[model])
            for metric, value in observed.items():
                assert np.isclose(row[metric], value, atol=1e-12), (seed, model, metric)
            clean_row = frames["extended_attack.csv"][(frames["extended_attack.csv"].Seed == seed) &
                (frames["extended_attack.csv"].Model == model) & (frames["extended_attack.csv"].Budget == 0)].iloc[0]
            recall = ((z[model] >= .5) & (z["y"] == 1)).sum() / (z["y"] == 1).sum()
            assert np.isclose(clean_row.Recall, recall, atol=1e-12)
    assert (frames["all_inference_latency.csv"].Threads == 1).all()

    print("PASS: principal and extended inventories, indices, probabilities, low-FPR metrics, attack recall, latency protocol, and default-gate metrics are consistent.")


if __name__ == "__main__":
    main()
