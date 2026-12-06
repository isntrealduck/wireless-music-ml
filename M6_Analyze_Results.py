"""ELCE 462 | M6: evaluate M5 jitter-buffer results across independent synthetic traces.

Usage from the SAME project directory as the M3/M4/M5 scripts:
    python M6_Analyze_Results.py
    python M6_Analyze_Results.py --validation-sweep

Required input: m5_outputs/m5_all_test_traces.csv (created by M5 --suite).
Generates descriptive statistics, paired per-seed differences, plots, and a short
Markdown discussion. Optional --validation-sweep uses *validation* seeds 91-93
only; it does not tune on the test data. Reproducible, synthetic-only analysis.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("stable", "spikes", "shift", "wireless")
METHODS = ("Fixed", "Statistical adaptive", "ML predictive")
METRICS = (
    "mean_buffer_ms", "p95_buffer_ms", "late_received_pct",
    "true_drop_pct", "total_unavailable_pct",
)
METHOD_SHORT = {"Fixed": "Fixed", "Statistical adaptive": "Adaptive", "ML predictive": "ML"}


def load_rows(path: Path):
    if not path.is_file():
        raise SystemExit(
            f"Cannot find: {path}\n"
            "Run M5 first: python M5_Buffer_Integration.py --suite\n"
            "Then run this script from the same folder."
        )
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = set(("scenario", "seed", "method", *METRICS))
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise SystemExit(f"Missing M5 CSV columns: {sorted(missing)}")
        rows = []
        for line_no, row in enumerate(reader, 2):
            try:
                clean = {
                    "scenario": row["scenario"],
                    "seed": int(row["seed"]),
                    "method": row["method"],
                }
                clean.update({key: float(row[key]) for key in METRICS})
            except (ValueError, TypeError) as exc:
                raise SystemExit(f"Invalid M5 data on CSV line {line_no}: {exc}")
            if clean["scenario"] not in SCENARIOS or clean["method"] not in METHODS:
                raise SystemExit(f"Unexpected scenario/method on CSV line {line_no}: {clean}")
            if any(not math.isfinite(clean[key]) for key in METRICS):
                raise SystemExit(f"Nonfinite numeric value on CSV line {line_no}")
            rows.append(clean)
    if not rows:
        raise SystemExit("M5 suite CSV is empty")
    by_key = {}
    for row in rows:
        key = row["scenario"], row["seed"], row["method"]
        if key in by_key:
            raise SystemExit(f"Duplicate M5 row: {key}")
        by_key[key] = row
    for scenario in SCENARIOS:
        seeds = sorted({r["seed"] for r in rows if r["scenario"] == scenario})
        if len(seeds) < 2:
            raise SystemExit(f"Need >=2 test seeds for {scenario}; found {len(seeds)}")
        for seed in seeds:
            for method in METHODS:
                if (scenario, seed, method) not in by_key:
                    raise SystemExit(f"Missing paired method result: {scenario}, seed {seed}, {method}")
    return rows, by_key


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    output = []
    for scenario in SCENARIOS:
        for method in METHODS:
            subset = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            row = {"scenario": scenario, "method": method, "seeds": len(subset)}
            for metric in METRICS:
                vals = np.asarray([r[metric] for r in subset], dtype=float)
                row[f"{metric}_mean"] = float(vals.mean())
                row[f"{metric}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
                row[f"{metric}_min"] = float(vals.min())
                row[f"{metric}_max"] = float(vals.max())
            output.append(row)
    return output


def boot_ci(delta: np.ndarray, rng: np.random.Generator, n_resamples: int = 10000):
    """Paired SEED-level percentile bootstrap; descriptive at small n."""
    draws = rng.integers(0, len(delta), size=(n_resamples, len(delta)))
    bootmeans = delta[draws].mean(axis=1)
    return tuple(float(v) for v in np.quantile(bootmeans, [.025, .975]))


def paired_comparisons(by_key):
    detail = []
    summary = []
    rng = np.random.default_rng(2026)
    for scenario in SCENARIOS:
        seeds = sorted({s for (sc, s, meth) in by_key if sc == scenario and meth == "ML predictive"})
        for baseline in ("Statistical adaptive", "Fixed"):
            for seed in seeds:
                ml = by_key[scenario, seed, "ML predictive"]
                base = by_key[scenario, seed, baseline]
                detail.append({
                    "scenario": scenario, "seed": seed, "baseline": baseline,
                    "delta_mean_buffer_ms": ml["mean_buffer_ms"] - base["mean_buffer_ms"],
                    "delta_p95_buffer_ms": ml["p95_buffer_ms"] - base["p95_buffer_ms"],
                    "delta_late_pct_points": ml["late_received_pct"] - base["late_received_pct"],
                    "delta_unavailable_pct_points": ml["total_unavailable_pct"] - base["total_unavailable_pct"],
                })
            subset = [r for r in detail if r["scenario"] == scenario and r["baseline"] == baseline]
            diff_b = np.array([r["delta_mean_buffer_ms"] for r in subset])
            diff_l = np.array([r["delta_late_pct_points"] for r in subset])
            diff_u = np.array([r["delta_unavailable_pct_points"] for r in subset])
            b_lo, b_hi = boot_ci(diff_b, rng)
            l_lo, l_hi = boot_ci(diff_l, rng)
            summary.append({
                "scenario": scenario, "baseline": baseline, "seeds": len(seeds),
                "mean_delta_buffer_ms": float(diff_b.mean()),
                "bootstrap95_delta_buffer_lower_ms": b_lo,
                "bootstrap95_delta_buffer_upper_ms": b_hi,
                "mean_delta_late_pct_points": float(diff_l.mean()),
                "bootstrap95_delta_late_lower_pp": l_lo,
                "bootstrap95_delta_late_upper_pp": l_hi,
                "mean_delta_unavailable_pct_points": float(diff_u.mean()),
                "seeds_ml_lower_mean_buffer": int(np.count_nonzero(diff_b < -1e-9)),
                "seeds_ml_lower_late_rate": int(np.count_nonzero(diff_l < -1e-9)),
                "seeds_ml_better_both": int(np.count_nonzero((diff_b < -1e-9) & (diff_l < -1e-9))),
                "seeds_ml_no_worse_both": int(np.count_nonzero((diff_b <= 1e-9) & (diff_l <= 1e-9))),
            })
    return detail, summary


def mean_sd_lookup(summary_rows):
    return {(r["scenario"], r["method"]): r for r in summary_rows}


def plot_metric(summary_rows, metric: str, title: str, ylabel: str, filepath: Path):
    lookup = mean_sd_lookup(summary_rows)
    x = np.arange(len(SCENARIOS), dtype=float)
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for i, method in enumerate(METHODS):
        mu = np.array([lookup[scenario, method][f"{metric}_mean"] for scenario in SCENARIOS])
        sd = np.array([lookup[scenario, method][f"{metric}_sd"] for scenario in SCENARIOS])
        ax.bar(x + (i - 1) * w, mu, w, yerr=sd, capsize=3,
               label=METHOD_SHORT[method], alpha=.87)
    ax.set_xticks(x, ["Stable", "Spikes", "Shift", "Wireless-like"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend()
    fig.text(.5, .015, "Bars: mean over 6 held-out seeds. Error bars: sample SD. Synthetic packet-deadline model.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(filepath, dpi=180)
    plt.close(fig)


def plot_tradeoff(rows, scenario, filepath):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    markers = {"Fixed": "s", "Statistical adaptive": "o", "ML predictive": "^"}
    for method in METHODS:
        subset = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
        x = np.array([r["mean_buffer_ms"] for r in subset])
        y = np.array([r["late_received_pct"] for r in subset])
        ax.scatter(x, y, label=f"{METHOD_SHORT[method]} (seed runs)", marker=markers[method],
                   s=38, alpha=.6)
        ax.scatter([x.mean()], [y.mean()], marker=markers[method], s=145,
                   edgecolor="black", linewidth=.7)
    ax.set(xlabel="Mean extra buffer delay (ms)",
           ylabel="Late received packets (%)",
           title=f"M6 | {scenario.capitalize()} — latency versus missed deadlines")
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)
    fig.text(.5, .015, "Each small marker: one held-out seed; large outlined marker: method mean. Lower-left is preferred.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(filepath, dpi=180)
    plt.close(fig)


def plot_seed_deltas(paired_rows, filepath):
    subset = [r for r in paired_rows if r["scenario"] == "spikes" and r["baseline"] == "Statistical adaptive"]
    seeds = [r["seed"] for r in subset]
    b = [r["delta_mean_buffer_ms"] for r in subset]
    l = [r["delta_late_pct_points"] for r in subset]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(b, l, s=80)
    for seed, xb, yl in zip(seeds, b, l):
        ax.annotate(str(seed), (xb, yl), xytext=(5, 5), textcoords="offset points")
    ax.axvline(0, color="gray", lw=1)
    ax.axhline(0, color="gray", lw=1)
    ax.set(xlabel="ML minus adaptive: average buffer delay (ms)",
           ylabel="ML minus adaptive: late packet rate (percentage points)",
           title="M6 | Paired congestion-spike comparison by seed")
    ax.grid(alpha=.2)
    fig.text(.5, .015, "Lower-left quadrant: ML uses less average buffering AND misses fewer deadlines.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(filepath, dpi=180)
    plt.close(fig)


def percent_reduction(new: float, old: float):
    if abs(old) < 1e-12:
        return "undefined (baseline is zero)"
    return f"{(old-new)/old * 100:.1f}%"


def write_discussion(out: Path, rows, summary_rows, comparison_rows, src: Path):
    look = mean_sd_lookup(summary_rows)
    lines = [
        "# M6: Synthetic Experimental Evaluation — Report Notes",
        "",
        f"Source data: `{src.name}`. This document was generated from CSVs, not hand-entered results.",
        "",
        "## Experimental scope",
        "",
        "The test suite evaluates 3 buffering methods under 4 synthetic network scenarios,",
        "with 6 held-out random seeds and 20,000 packets per scenario/seed. It uses the",
        "same simulated traces for all methods, enabling paired comparisons. The simulator",
        "measures whether received packets meet simplified playout deadlines; it does not",
        "stream audio, emulate a full Wi-Fi PHY/MAC stack, or measure subjective music quality.",
        "",
        "## Mean results by scenario",
        "",
        "| Scenario | Method | Mean buffer (ms) | Buffer p95 (ms) | Late received (%) | Total unavailable (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for scenario in SCENARIOS:
        for method in METHODS:
            r = look[scenario, method]
            lines.append(
                f"| {scenario} | {METHOD_SHORT[method]} | "
                f"{r['mean_buffer_ms_mean']:.3f} ± {r['mean_buffer_ms_sd']:.3f} | "
                f"{r['p95_buffer_ms_mean']:.3f} ± {r['p95_buffer_ms_sd']:.3f} | "
                f"{r['late_received_pct_mean']:.3f} ± {r['late_received_pct_sd']:.3f} | "
                f"{r['total_unavailable_pct_mean']:.3f} ± {r['total_unavailable_pct_sd']:.3f} |"
            )
    lines += [
        "",
        "Values are *mean ± sample standard deviation across seeds*. They are not confidence",
        "intervals. 'Late received' excludes physically dropped packets from the denominator;",
        "'Total unavailable' counts both true drops and late received packets.",
        "",
        "## ML versus statistical adaptive buffering",
        "",
    ]
    for scenario in SCENARIOS:
        m, a = look[scenario,"ML predictive"], look[scenario,"Statistical adaptive"]
        p = next(r for r in comparison_rows if r["scenario"] == scenario and r["baseline"] == "Statistical adaptive")
        lines.append(
            f"- **{scenario}**: ML mean buffer {m['mean_buffer_ms_mean']:.3f} ms vs "
            f"adaptive {a['mean_buffer_ms_mean']:.3f} ms (relative reduction "
            f"{percent_reduction(m['mean_buffer_ms_mean'],a['mean_buffer_ms_mean'])}); "
            f"late packets {m['late_received_pct_mean']:.3f}% vs {a['late_received_pct_mean']:.3f}% "
            f"(relative reduction {percent_reduction(m['late_received_pct_mean'],a['late_received_pct_mean'])}). "
            f"ML strictly improves **both** seed-level metrics in {p['seeds_ml_better_both']}/{p['seeds']} runs."
        )
    lines += [
        "",
        "## Paired uncertainty analysis",
        "",
        "The `m6_paired_summary.csv` file includes seed-paired differences and a 95%",
        "percentile bootstrap interval for their mean. With only six random seeds per",
        "scenario, these intervals are exploratory and should not be represented as",
        "strong confirmatory evidence or as uncertainty across real wireless networks.",
        "",
        "## Interpretation and limitations",
        "",
        "1. A lower average buffer and lower late-packet rate favor the same method;",
        "   otherwise there is a latency–reliability trade-off rather than a single winner.",
        "2. A small late-packet rate can still be accompanied by a large 95th-percentile",
        "   buffer; examine tail buffering costs separately.",
        "3. Packet drops cannot be recovered by waiting longer. Compare `total_unavailable_pct`",
        "   in the wireless-like scenario to account for both kinds of unavailability.",
        "4. Training and testing use distinct synthetic random seeds, but all synthetic",
        "   traces follow the same generator families. Generalization to real Wi-Fi/5G",
        "   networks, DUST traces, clock drift, and actual musical synchronization is unknown.",
        "5. The script treats each 20-packet control window as having a single chosen",
        "   deadline budget. It does not simulate the audio artifacts of changing an",
        "   already-playing stream's playout schedule or control-loop overhead.",
        "6. Do not select algorithm settings based on the held-out test suite. If exploring",
        "   new safety margins, use the separate validation-seed sensitivity experiment.",
        "",
        "## Files and reproducibility",
        "",
        "- `m6_scenario_stats.csv`: mean, SD, min/max for all main metrics.",
        "- `m6_seed_paired_differences.csv`: paired ML minus baseline values.",
        "- `m6_paired_summary.csv`: paired differences, bootstrap intervals, win counts.",
        "- `m6_*png`: buffer, lateness, unavailability, scenario trade-off and paired plots.",
        "",
        "This is an **experimental result on synthetic data**, not a demonstration of",
        "a practical multi-musician real-time streaming application.",
    ]
    (out / "M6_Results_Discussion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validation_margin_sweep(out: Path, model_path: Path, n_packets: int = 20_000):
    """Sensitivity experiment on *validation seeds only*; does NOT read test-set metrics.

    Computationally more expensive than the standard M6 CSV analysis.
    """
    from M3_Jitter_Buffer_Simulator import CONTROL_PACKETS, B_MIN, B_MAX, evaluate, generate_trace
    from M4_Train_Model import trace_to_examples, FEATURE_NAMES
    from M5_Buffer_Integration import load_model

    out.mkdir(parents=True, exist_ok=True)
    model, sha = load_model(model_path)
    margins = (0., 0.5, 1., 2., 3., 5.)
    records = []
    print("\nOptional validation-only margin sweep on seeds 91–93 ...")
    for scenario in SCENARIOS:
        for seed in (91, 92, 93):
            _, _, q, lost = generate_trace(n_packets, scenario, seed)
            X, _, _ = trace_to_examples(scenario, seed, n_packets)
            if X.shape[1] != len(FEATURE_NAMES):
                raise RuntimeError("M4 feature shape changed; check your M4 version")
            pred = np.clip(model.predict(X), B_MIN, B_MAX)
            recent_p975 = X[:, 9]
            warmup = X[:, 13] < 20
            for margin in margins:
                ml_b = np.repeat(np.clip(pred + margin, B_MIN, B_MAX), CONTROL_PACKETS)[:n_packets]
                adapt_win = np.clip(recent_p975 + margin, B_MIN, B_MAX)
                adapt_win[warmup] = 8.0
                adapt_b = np.repeat(adapt_win, CONTROL_PACKETS)[:n_packets]
                for method, b in (("ML predictive", ml_b), ("Statistical adaptive", adapt_b)):
                    ev = evaluate(b, q, lost)
                    records.append({
                        "scenario": scenario, "seed": seed, "method": method,
                        "safety_margin_ms": margin,
                        **{key: ev[key] for key in METRICS},
                    })
            print(f"  {scenario} seed {seed} done")
    write_csv(out / "m6_validation_margin_sweep.csv", records)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method in ("Statistical adaptive", "ML predictive"):
        subset = [r for r in records if r["method"] == method and r["scenario"] == "spikes"]
        xs, ys = [], []
        for margin in margins:
            sel = [r for r in subset if r["safety_margin_ms"] == margin]
            xs.append(np.mean([r["mean_buffer_ms"] for r in sel]))
            ys.append(np.mean([r["late_received_pct"] for r in sel]))
        ax.plot(xs, ys, "o-", label=METHOD_SHORT[method])
        for m, x, y in zip(margins, xs, ys):
            ax.annotate(f"+{m:g} ms", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Mean buffering delay (ms)", ylabel="Late received packets (%)",
           title="M6 | Validation-seed safety-margin sensitivity (spikes)")
    ax.grid(alpha=.2)
    ax.legend()
    fig.text(.5, .015, "Validation seeds 91–93 only. Do not select parameters using held-out test results.",
             fontsize=9, ha="center")
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(out / "m6_validation_margin_tradeoff.png", dpi=180)
    plt.close(fig)
    print(f"Saved validation margin sensitivity in {out}; model SHA prefix {sha}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "m5_outputs" / "m5_all_test_traces.csv")
    p.add_argument("--out", type=Path, default=ROOT / "m6_outputs")
    p.add_argument("--validation-sweep", action="store_true",
                   help="optional extra experiment on validation seeds 91-93 (slower)")
    p.add_argument("--model", type=Path,
                   default=ROOT / "m4_outputs" / "m4_trained_model.joblib")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, by_key = load_rows(args.input)
    summary = summarize(rows)
    paired, paired_summary = paired_comparisons(by_key)
    write_csv(args.out / "m6_scenario_stats.csv", summary)
    write_csv(args.out / "m6_seed_paired_differences.csv", paired)
    write_csv(args.out / "m6_paired_summary.csv", paired_summary)

    plot_metric(summary, "mean_buffer_ms", "Mean extra buffering delay by scenario",
                "Mean extra buffer (ms)", args.out / "m6_mean_buffer_by_scenario.png")
    plot_metric(summary, "late_received_pct", "Late received packets by scenario",
                "Late received packets (%)", args.out / "m6_late_rate_by_scenario.png")
    plot_metric(summary, "total_unavailable_pct", "Total unavailable packets by scenario",
                "Unavailable packets (%)", args.out / "m6_unavailable_by_scenario.png")
    plot_metric(summary, "p95_buffer_ms", "95th-percentile buffering delay by scenario",
                "95th-percentile extra buffer (ms)", args.out / "m6_p95_buffer_by_scenario.png")
    for scenario in SCENARIOS:
        plot_tradeoff(rows, scenario, args.out / f"m6_tradeoff_{scenario}.png")
    plot_seed_deltas(paired, args.out / "m6_paired_spikes.png")
    write_discussion(args.out, rows, summary, paired_summary, args.input)

    print("\nM6 comparison of held-out synthetic traces (mean ± SD across seeds):")
    for scenario in SCENARIOS:
        print(f"\n{scenario.upper()}")
        for r in summary:
            if r["scenario"] == scenario:
                print(f"  {METHOD_SHORT[r['method']]:<10} | buffer {r['mean_buffer_ms_mean']:.3f} ± {r['mean_buffer_ms_sd']:.3f} ms"
                      f" | late {r['late_received_pct_mean']:.3f} ± {r['late_received_pct_sd']:.3f}%"
                      f" | unavailable {r['total_unavailable_pct_mean']:.3f}%")
        paired = next(x for x in paired_summary
                      if x["scenario"] == scenario and x["baseline"] == "Statistical adaptive")
        print(f"  ML improves BOTH metrics in {paired['seeds_ml_better_both']}/{paired['seeds']} seeds vs adaptive")
    print(f"\nSaved M6 tables, plots and draft discussion to: {args.out.resolve()}")
    if args.validation_sweep:
        validation_margin_sweep(args.out, args.model)
    else:
        print("Optional: add --validation-sweep to study safety-margin sensitivity on validation traces.")
    print("NOTE: synthetic packet-deadline simulation only; no real audio or real wireless measurement.")


if __name__ == "__main__":
    main()
