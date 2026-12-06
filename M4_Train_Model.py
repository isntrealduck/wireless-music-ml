"""ELCE 462 — M4: train a 95th-percentile network-delay predictor.

Run in the same directory as M3_Jitter_Buffer_Simulator.py:
    python M4_Train_Model.py --smoke-test
    python M4_Train_Model.py

The synthetic traces are generated independently for training, validation,
and testing. Every input feature is derived ONLY from packets received before
its prediction time. Future-window information is used only as a supervised
learning target. This is not a real Wi-Fi or audio-streaming experiment.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_pinball_loss

from M3_Jitter_Buffer_Simulator import CONTROL_PACKETS, generate_trace

SCENARIOS = ("stable", "spikes", "shift", "wireless")
SEEDS_FULL = {"train": range(1, 9), "validation": (91, 92, 93), "test": range(201, 207)}
SEEDS_QUICK = {"train": (1, 2), "validation": (91,), "test": (201,)}
FEATURE_NAMES = (
    "last_q", "mean20", "std20", "max20", "p95_20", "mean100", "std100",
    "p90_200", "p95_200", "p975_200", "max200", "positive_fraction20",
    "old_mean100", "received_count", "age_last_received_ms"
)


def trace_to_examples(scenario: str, seed: int, packet_count: int):
    """Build features at the START of each 20-packet decision window."""
    send, arrival, excess_delay, dropped = generate_trace(packet_count, scenario, seed)
    arrival_order = np.argsort(arrival, kind="stable")
    last_200 = deque(maxlen=200)
    pointer = 0
    last_arrival = -1.0
    X, y, baseline = [], [], []

    for start in range(0, packet_count, CONTROL_PACKETS):
        decision_time = send[start]
        # Only include packets which have ALREADY arrived at decision time.
        while pointer < packet_count and arrival[arrival_order[pointer]] <= decision_time:
            i = int(arrival_order[pointer])
            pointer += 1
            assert i < start, "Future packet leaked into the input features"
            assert not dropped[i]
            last_200.append(float(excess_delay[i]))
            last_arrival = float(arrival[i])

        h = np.asarray(last_200, dtype=float)

        def summarize(values):
            if len(values) == 0:
                return (0., 0., 0., 0.)
            return (float(np.mean(values)), float(np.std(values)),
                    float(np.max(values)), float(np.quantile(values, .95)))

        m20, sd20, max20, p95_20 = summarize(h[-20:])
        m100, sd100, _, _ = summarize(h[-100:])
        old_mean = float(h[-200:-100].mean()) if len(h) > 100 else m100
        p90, p95, p975 = (np.quantile(h, [.90, .95, .975])
                           if len(h) else (0., 0., 0.))
        feature_row = [
            float(h[-1]) if len(h) else 0., m20, sd20, max20, p95_20,
            m100, sd100, float(p90), float(p95), float(p975),
            float(np.max(h)) if len(h) else 0.,
            float(np.mean(h[-20:] > 5)) if len(h) else 0.,
            old_mean, min(len(h), 200),
            min(decision_time - last_arrival, 1000.) if last_arrival >= 0 else 1000.,
        ]
        X.append(feature_row)

        # Target is the upper-tail delay IN THE NEXT 20 PACKETS, for training only.
        end = min(start + CONTROL_PACKETS, packet_count)
        next_q = excess_delay[start:end][~dropped[start:end]]
        y.append(float(np.quantile(next_q, .95)) if len(next_q) else 0.)
        # A simple NON-ML comparator: the observed recent 95th percentile.
        baseline.append(float(p95))

    return np.asarray(X), np.asarray(y), np.asarray(baseline)


def load_split(seeds, count):
    x_batches, y_batches, base_batches, names = [], [], [], []
    for scenario in SCENARIOS:
        for seed in seeds:
            X, y, base = trace_to_examples(scenario, seed, count)
            x_batches.append(X)
            y_batches.append(y)
            base_batches.append(base)
            names.extend([scenario] * len(y))
    return (np.concatenate(x_batches), np.concatenate(y_batches),
            np.concatenate(base_batches), np.asarray(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="quick small training run")
    args = parser.parse_args()
    output = Path("m4_outputs_smoke" if args.smoke_test else "m4_outputs")
    output.mkdir(exist_ok=True)
    seeds = SEEDS_QUICK if args.smoke_test else SEEDS_FULL
    count = 4_000 if args.smoke_test else 20_000
    started = time.time()

    print("Generating independent synthetic packet traces...")
    X_train, y_train, _, _ = load_split(seeds["train"], count)
    X_val, y_val, naive_val, _ = load_split(seeds["validation"], count)
    X_test, y_test, naive_test, groups = load_split(seeds["test"], count)
    print(f"Training windows: {len(y_train):,}; validation: {len(y_val):,}; test: {len(y_test):,}")

    # Exact architecture/parameters used in the exploratory term-paper benchmark.
    model = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.95, max_iter=90,
        max_leaf_nodes=15, min_samples_leaf=80, learning_rate=0.07,
        l2_regularization=1.0, early_stopping=False, random_state=17,
    )
    print("Fitting model...")
    model.fit(X_train, y_train)
    val_pred = np.clip(model.predict(X_val), 0, 25)
    test_pred = np.clip(model.predict(X_test), 0, 25)

    def score(y, pred):
        return {
            "pinball_loss_95": float(mean_pinball_loss(y, pred, alpha=.95)),
            "mae_ms": float(mean_absolute_error(y, pred)),
            "fraction_actual_above_prediction": float(np.mean(y > pred)),
        }

    results = {
        "validation_ml": score(y_val, val_pred),
        "validation_recent_p95": score(y_val, naive_val),
        "heldout_ml": score(y_test, test_pred),
        "heldout_recent_p95": score(y_test, naive_test),
    }
    print("\nEvaluation (the lower pinball loss, the better):")
    for key, numbers in results.items():
        print(f"{key:>25} | pinball={numbers['pinball_loss_95']:.4f} | "
              f"MAE={numbers['mae_ms']:.3f} ms | "
              f"above prediction={100*numbers['fraction_actual_above_prediction']:.1f}%")

    # Save a fitted model for future M5 buffering integration.
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES},
                output / "m4_trained_model.joblib")

    with (output / "m4_test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "actual_next_window_p95_ms", "predicted_p95_ms", "recent_p95_ms"])
        writer.writerows(zip(groups, np.round(y_test, 5),
                             np.round(test_pred, 5), np.round(naive_test, 5)))

    # The first held-out "spikes" recording (first 200 decision windows).
    subset = np.flatnonzero(groups == "spikes")[:200]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(y_test[subset], label="Actual next-window p95", lw=1.3)
    ax.plot(test_pred[subset], label="ML prediction", lw=1.3)
    ax.set(title="M4 | Held-out congestion trace (synthetic)",
           xlabel="Decision window (100 ms)", ylabel="Excess delay (ms)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "m4_prediction_plot.png", dpi=170)
    plt.close(fig)

    summary = {
        "status": "exploratory synthetic ML experiment, not a real Wi-Fi validation",
        "model": "HistGradientBoostingRegressor / quantile=0.95",
        "n_packets_per_trace": count, "windows_per_trace": count // CONTROL_PACKETS,
        "scenarios": SCENARIOS,
        "split_seeds": {key: list(value) for key, value in seeds.items()},
        "features": FEATURE_NAMES, "metrics": results,
        "scikit_learn_version": sklearn.__version__,
        "elapsed_seconds": time.time() - started,
    }
    (output / "m4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved trained model, plot, predictions and summary in: {output.resolve()}")
    print("NEXT: M5 uses model.predict(...) to choose a causal buffer budget.")


if __name__ == "__main__":
    main()
