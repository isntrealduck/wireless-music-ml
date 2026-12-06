# ELCE 462 — M6: Analysis and validation of M5 results

## What this milestone answers

You have already implemented and trained M4 and used it for receiver-side buffer decisions in M5. M6 evaluates **how consistently** the three policies perform across held-out synthetic traces, and where the ML method does *not* dominate conventional buffering.

M6 does **not** retrain the model. It uses the full M5 output from your machine and computes:

1. Per-scenario **mean ± sample standard deviation across six test seeds** for mean buffer, 95th-percentile buffer, late-received-packet rate, true packet loss, and total unavailable-packet rate.
2. **Paired, seed-by-seed comparisons** of ML versus statistical adaptive and fixed buffering, including descriptive paired bootstrap intervals.
3. Latency-versus-reliability plots and a report-ready Markdown discussion.
4. Optionally: a **validation-only margin sweep** to check sensitivity to the safety-margin parameter, without tuning on the held-out test traces.

## Setup

Put these two files into the same VS Code project folder as `M3_Jitter_Buffer_Simulator.py`, `M4_Train_Model.py`, and `M5_Buffer_Integration.py`:

- `M6_Analyze_Results.py`
- `README_M6.md`

Keep your existing `m4_outputs` model and `m5_outputs` files. Required Python packages are the same as for M4/M5: NumPy, Matplotlib, scikit-learn, joblib.

## Step 1 — Make sure the complete M5 suite is saved

In your VS Code PowerShell terminal, run:

```powershell
.\.venv\Scripts\python.exe M5_Buffer_Integration.py --suite
```

Your `m5_outputs` folder must contain `m5_all_test_traces.csv`. A single `--smoke-test` output does not replace the full suite.

## Step 2 — Run M6 analysis on YOUR experiment

```powershell
.\.venv\Scripts\python.exe M6_Analyze_Results.py
```

This reads the CSV you produced on your laptop. It does not substitute someone else's M5 results.

Expected output directory:

```text
m6_outputs/
  m6_scenario_stats.csv
  m6_seed_paired_differences.csv
  m6_paired_summary.csv
  m6_mean_buffer_by_scenario.png
  m6_late_rate_by_scenario.png
  m6_unavailable_by_scenario.png
  m6_p95_buffer_by_scenario.png
  m6_tradeoff_stable.png
  m6_tradeoff_spikes.png
  m6_tradeoff_shift.png
  m6_tradeoff_wireless.png
  m6_paired_spikes.png
  M6_Results_Discussion.md
```

**Start by opening `M6_Results_Discussion.md`, `m6_tradeoff_spikes.png`, `m6_paired_spikes.png`, and `m6_p95_buffer_by_scenario.png`.**

### What should you look for?

- **Spikes and wireless-like:** does ML reduce both mean extra buffer delay and late-packet rate for all seeds, not just on average?
- **Stable:** ML may use more buffer than the rule-based method. That is a real trade-off, not something to hide.
- **Shift:** ML may reduce lateness but require more buffering. Again, no universal winner.
- **Wireless-like:** physically lost packets are separate from late packets. Check total unavailable rate, not just `late_received_pct`.
- **Buffer tails:** an algorithm with a low *mean* buffer can still use large buffers occasionally. Report `p95_buffer_ms` as well.

The paired bootstrap intervals quantify variation across six synthetic random seeds only. Do not present them as evidence of reliability in real Wi-Fi or 5G deployments.

## Step 3 (optional) — Sensitivity to safety margin, using validation traces

```powershell
.\.venv\Scripts\python.exe M6_Analyze_Results.py --validation-sweep
```

This additional experiment loads your trained M4 model and evaluates safety margins of `0`, `0.5`, `1`, `2`, `3`, and `5` milliseconds using M4 validation seeds 91–93, not M5's held-out test seeds 201–206. It saves:

- `m6_validation_margin_sweep.csv`
- `m6_validation_margin_tradeoff.png`

The sweep takes longer because it generates new traces and recomputes causal features. The standard M6 command above is much faster.

**Scientific safeguard:** Do not choose a new safety margin after studying the M5 test results, then describe its performance on the same test seeds as a fresh confirmatory test. If you change the policy, clearly call that exploratory and use a new independent test set for confirmation.

## Step 4 — Version-control your source code

```powershell
git add M6_Analyze_Results.py README_M6.md
git commit -m "Complete M6 per-seed evaluation and tradeoff analysis"
git push
```

Do not commit your `.venv`, `.joblib` model, or huge generated outputs without deliberate repo organization. It is fine to select a few generated figures/CSV results for inclusion in your final report, but verify your `.gitignore` first.

## How to write the report's evaluation section

Use the *actual numbers from your machine's generated CSV* and state:

- The comparison uses four synthetically generated scenario families and six held-out seeds per scenario.
- All three methods are evaluated on the same generated packets for each scenario/seed.
- Results are reported as means and standard deviations, not one cherry-picked trace.
- ML prediction quality was evaluated in M4; end-to-end packet-deadline proxy behavior is evaluated in M5/M6.
- Explain both successful and unsuccessful scenarios, including occasional increased buffering.
- Clearly state that synthetic packet deadlines are **not actual audio continuity metrics**, no real signal measurements (DUST, Wi-Fi, or 5G) have yet been evaluated, and buffer rescheduling is simplified.

## Milestone completion checklist

- [ ] Full M5 suite CSV exists and contains all 4 × 6 × 3 = **72 method-level rows**.
- [ ] M6 summary tables generated without errors.
- [ ] Paired comparisons and variation across seeds examined.
- [ ] Plots interpreted for the four scenarios.
- [ ] Limitations documented honestly.
- [ ] M6 code committed to GitHub.

This completes **M6 within the scope of the synthetic proof-of-concept**. Real trace validation can remain identified as future work if the course deadline does not permit it.
