r"""ELCE 462 / M5: use YOUR saved M4 model to control a synthetic jitter buffer.

Place this file alongside M3_Jitter_Buffer_Simulator.py and M4_Train_Model.py.
Requires the trained model saved by `python M4_Train_Model.py`.

Examples (Windows PowerShell, from your project folder):
    .\.venv\Scripts\python.exe M5_Buffer_Integration.py --smoke-test
    .\.venv\Scripts\python.exe M5_Buffer_Integration.py --scenario spikes --seed 201
    .\.venv\Scripts\python.exe M5_Buffer_Integration.py --suite

This is a synthetic packet-deadline proxy, NOT a working streaming audio app.
Model features use only packets that had already arrived when each decision is made.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from M3_Jitter_Buffer_Simulator import (
    B_MAX, B_MIN, BASE_DELAY_MS, CONTROL_PACKETS,
    T_MS, choose_buffers, evaluate, generate_trace,
)
from M4_Train_Model import FEATURE_NAMES, SCENARIOS, trace_to_examples

ROOT = Path(__file__).resolve().parent
METHODS = ("Fixed", "Statistical adaptive", "ML predictive")

# These were selected on separate validation traces in the exploratory report.
# They are NOT tuned using the held-out M5 traces below.
REPORT_FIXED_MS = 14.0
REPORT_ADAPTIVE_Q = 0.975
REPORT_ADAPTIVE_MARGIN_MS = 1.0
REPORT_ML_MARGIN_MS = 1.0


def load_model(path: Path):
    if not path.is_file():
        raise SystemExit(
            f"Missing trained model: {path}\n"
            "Run M4 first: .\\.venv\\Scripts\\python.exe M4_Train_Model.py\n"
            "Then rerun M5. The joblib model is normally excluded from GitHub by .gitignore."
        )
    payload = joblib.load(path)  # Only load models you created or trust.
    if tuple(payload.get("feature_names", ())) != tuple(FEATURE_NAMES):
        raise ValueError("M4 model feature list differs from M5 script. Re-train with current M4 code.")
    return payload["model"], hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def compute_buffers(X: np.ndarray, model, policy: str):
    """Compute a constant budget for each 20-packet window, BEFORE that window.

    X is created by M4.trace_to_examples: each row only uses received packets
    at or before the corresponding decision time. No future packet values enter X.
    """
    n_windows = len(X)
    ml_pred = np.clip(np.asarray(model.predict(X), dtype=float), B_MIN, B_MAX)
    ml_budget = np.clip(ml_pred + REPORT_ML_MARGIN_MS, B_MIN, B_MAX)

    if policy == "report":
        fixed_budget = np.full(n_windows, REPORT_FIXED_MS)
        # M4 feature 9 (zero-based 9) is the recent observed q97.5.
        recent_q975 = X[:, 9]
        adaptive_budget = np.clip(recent_q975 + REPORT_ADAPTIVE_MARGIN_MS, B_MIN, B_MAX)
        # Match M3's first-20-observations safety buffer.
        adaptive_budget[X[:, 13] < 20] = 8.0
    elif policy == "m3":
        fixed_budget = np.full(n_windows, 12.0)
        adaptive_budget = np.clip(X[:, 8] + 2.0, B_MIN, B_MAX)  # recent q95 + 2 ms
        adaptive_budget[X[:, 13] < 20] = 8.0
    else:
        raise ValueError(f"Unknown policy: {policy}")

    # One decision per window (20 packets); cannot vary within that window.
    return {
        "Fixed": np.repeat(fixed_budget, CONTROL_PACKETS),
        "Statistical adaptive": np.repeat(adaptive_budget, CONTROL_PACKETS),
        "ML predictive": np.repeat(ml_budget, CONTROL_PACKETS),
    }, ml_pred


def run_trace(scenario: str, seed: int, n_packets: int, model, policy: str):
    send, arrival, excess_q, lost = generate_trace(n_packets, scenario, seed)
    # Reuse EXACTLY M4's feature extraction and feature ordering.
    # Its future-window targets are returned for AFTERWARD evaluation only.
    X, future_q95_targets, _ = trace_to_examples(scenario, seed, n_packets)
    assert X.shape == (len(range(0, n_packets, CONTROL_PACKETS)), len(FEATURE_NAMES))
    budgets, predicted_q95 = compute_buffers(X, model, policy)
    results = {}
    for name in METHODS:
        b = budgets[name][:n_packets]
        results[name] = evaluate(b, excess_q, lost)
    return {
        "scenario": scenario, "seed": seed, "n": n_packets,
        "send": send, "arrival": arrival, "q": excess_q, "lost": lost,
        "budgets": budgets, "results": results,
        "future_targets": future_q95_targets,
        "predicted_q95": predicted_q95,
    }


def print_result(rec):
    print(f"\nScenario={rec['scenario']} | Seed={rec['seed']} | "
          f"Packets={rec['n']:,} | Duration={rec['n'] * T_MS / 1000:.1f} s")
    print(f"{'Method':<23} {'Mean B (ms)':>12} {'p95 B (ms)':>12} "
          f"{'Late (%)':>10} {'Lost (%)':>10} {'Unavail. (%)':>13}")
    for name in METHODS:
        x = rec["results"][name]
        print(f"{name:<23} {x['mean_buffer_ms']:>12.3f} {x['p95_buffer_ms']:>12.3f} "
              f"{x['late_received_pct']:>10.3f} {x['true_drop_pct']:>10.3f} "
              f"{x['total_unavailable_pct']:>13.3f}")


def save_example(rec, out: Path, policy: str):
    out.mkdir(parents=True, exist_ok=True)
    keys = ("mean_buffer_ms", "p95_buffer_ms", "late_received_pct",
            "true_drop_pct", "total_unavailable_pct")
    with (out / "m5_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", *keys])
        for name in METHODS:
            w.writerow([name, *[round(rec["results"][name][k], 6) for k in keys]])

    with (out / "m5_window_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window", "decision_time_ms", "actual_future_window_q95_ms",
                    "ml_predicted_future_window_q95_ms", "fixed_budget_ms",
                    "adaptive_budget_ms", "ml_budget_ms"])
        for k, (actual, pred) in enumerate(zip(rec["future_targets"], rec["predicted_q95"])):
            i = k * CONTROL_PACKETS
            w.writerow([k, i * T_MS, float(actual), float(pred),
                        *[float(rec["budgets"][name][i]) for name in METHODS]])

    n = rec["n"]
    lo, hi = (350, min(n, 1100)) if n > 1100 else (0, n)
    idx = np.arange(lo, hi)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(idx, BASE_DELAY_MS + rec["q"][lo:hi], lw=1, color="#357fc4",
            label="Simulated network delay")
    for name, color in zip(METHODS, ["#c28d42", "#28a487", "#b75bc9"]):
        ax.step(idx, BASE_DELAY_MS + rec["budgets"][name][lo:hi],
                where="post", lw=1.5, color=color, label=f"{name}: deadline")
    ax.set(xlabel="Packet number", ylabel="Network delay / deadline (ms)",
           title=f"M5 | Synthetic {rec['scenario']} trace, seed {rec['seed']}")
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "m5_delays_and_deadlines.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for name, color in zip(METHODS, ["#c28d42", "#28a487", "#b75bc9"]):
        b = rec["budgets"][name][:n]
        ax.scatter(rec["results"][name]["mean_buffer_ms"],
                   rec["results"][name]["late_received_pct"],
                   label=name, s=130, color=color)
    ax.set(xlabel="Mean extra buffer delay (ms)", ylabel="Late received packets (%)",
           title="M5 | Latency versus reliability (lower-left is preferred)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "m5_latency_vs_late_rate.png", dpi=170)
    plt.close(fig)

    print(f"Saved CSVs and graphs to: {out.resolve()}")


def save_suite(records, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    metric_keys = ("mean_buffer_ms", "p95_buffer_ms", "late_received_pct",
                   "true_drop_pct", "total_unavailable_pct")
    rows = []
    for rec in records:
        for name in METHODS:
            res = rec["results"][name]
            rows.append({"scenario": rec["scenario"], "seed": rec["seed"],
                         "method": name, **{k: res[k] for k in metric_keys}})
    with (out / "m5_all_test_traces.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    means = []
    for scenario in SCENARIOS:
        for method in METHODS:
            subset = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            means.append({"scenario": scenario, "method": method, "traces": len(subset),
                          **{k: float(np.mean([r[k] for r in subset])) for k in metric_keys}})
    with (out / "m5_scenario_means.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=means[0].keys()); w.writeheader(); w.writerows(means)
    print("\nMean results across six held-out seeds per scenario:")
    print(f"{'Scenario':<12} {'Method':<22} {'Mean B':>9} {'Late %':>10} {'Unavailable %':>15}")
    for r in means:
        print(f"{r['scenario']:<12} {r['method']:<22} {r['mean_buffer_ms']:>9.3f} "
              f"{r['late_received_pct']:>10.3f} {r['total_unavailable_pct']:>15.3f}")
    print(f"Saved complete per-seed and per-scenario tables to: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=ROOT / "m4_outputs" / "m4_trained_model.joblib")
    parser.add_argument("--scenario", choices=SCENARIOS, default="spikes")
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--packets", type=int, default=20_000)
    parser.add_argument("--out", type=Path, default=ROOT / "m5_outputs")
    parser.add_argument("--policy", choices=("report", "m3"), default="report",
                        help="report: validation-tuned settings; m3: original baseline settings")
    parser.add_argument("--suite", action="store_true",
                        help="test all four scenarios and held-out seeds 201-206")
    parser.add_argument("--smoke-test", action="store_true",
                        help="quick check: 4000 packets using your real trained M4 model")
    args = parser.parse_args()
    if args.smoke_test:
        args.packets = 4_000
    if args.packets < 100:
        parser.error("--packets must be at least 100")
    model, digest = load_model(args.model)
    print(f"Loaded YOUR M4 model: {args.model} | SHA-256 prefix: {digest}")
    print(f"Buffer settings: {args.policy}; no tuning on test traces")
    if args.suite:
        if args.smoke_test:
            parser.error("--suite and --smoke-test cannot be combined")
        if args.packets != 20_000:
            parser.error("--suite requires the same 20,000 packets per trace as M4")
        recs = [run_trace(sc, seed, args.packets, model, args.policy)
                for sc in SCENARIOS for seed in range(201, 207)]
        save_suite(recs, args.out)
        example = next(r for r in recs if r["scenario"] == "spikes")
        save_example(example, args.out, args.policy)
    else:
        rec = run_trace(args.scenario, args.seed, args.packets, model, args.policy)
        print_result(rec)
        save_example(rec, args.out, args.policy)
    (args.out / "m5_run_info.json").write_text(json.dumps({
        "m4_model_path": str(args.model), "model_sha256_prefix": digest,
        "scenario": "all" if args.suite else args.scenario,
        "seed": "201-206" if args.suite else args.seed,
        "packets_per_trace": args.packets,
        "policy": args.policy,
        "report_validation_parameters": {
            "fixed_ms": REPORT_FIXED_MS, "adaptive_quantile": REPORT_ADAPTIVE_Q,
            "adaptive_margin_ms": REPORT_ADAPTIVE_MARGIN_MS,
            "ml_margin_ms": REPORT_ML_MARGIN_MS},
        "note": "Synthetic deadline-proxy experiment; not actual Wi-Fi or audio playback."
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
