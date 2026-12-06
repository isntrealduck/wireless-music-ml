# M5 — Use your trained M4 model to select jitter-buffer delays

This is an addition to your existing `wireless-music-ml` project. It **does not retrain** M4. It loads **your own** `m4_outputs/m4_trained_model.joblib` from the existing project, uses M4's 15 causal features and M3's packet simulation, then compares fixed, statistical-adaptive, and ML-predictive buffering on the **same test traces**.

## Step 1 — Add the script

Unzip this starter kit and copy `M5_Buffer_Integration.py` into the same folder as:

- `M3_Jitter_Buffer_Simulator.py`
- `M4_Train_Model.py`
- `m4_outputs/m4_trained_model.joblib`

The model `.joblib` file is on your computer; it is normally not pushed to GitHub. Do not download and run untrusted `.joblib` files.

## Step 2 — Run in your existing VS Code PowerShell terminal

The venv already works; you do not need to reinstall packages or retrain.

```powershell
.\.venv\Scripts\python.exe M5_Buffer_Integration.py --smoke-test
.\.venv\Scripts\python.exe M5_Buffer_Integration.py --scenario spikes --seed 201
```

To get the full comparison across 4 scenarios × 6 independently held-out seeds:

```powershell
.\.venv\Scripts\python.exe M5_Buffer_Integration.py --suite
```

Outputs appear in `m5_outputs/`: per-method CSVs, per-scenario CSV, a plot of network delays and playback deadlines, and a latency-versus-late-packet plot.

## What M5 actually does

At the **start** of each 20-packet (100-ms) prediction window, it builds exactly the 15 features used in M4 from packets received so far. The saved model predicts an upper quantile of the **next window's 95th-percentile excess delay**. M5 adds a fixed margin and uses that prediction as the *additional playback buffering budget* for all packets in that window. It never passes future-window labels to the model.

A packet is considered late if `excess_delay_ms > chosen_budget_ms`. This is a deadline proxy, not an implementation of audio playback. Missing packets are counted separately from late-arriving packets.

For comparison, the default policy uses the settings selected on **validation traces** in the earlier exploratory report:

- Fixed budget: **14 ms**.
- Statistical adaptive: recent **97.5th percentile + 1 ms**, initial 8-ms buffer until 20 observations.
- ML predictive: predicted threshold **+ 1 ms**, clipped to [0, 25] ms.

Those settings differ from the **original M3 demonstration** (fixed 12 ms, recent 95th percentile + 2 ms). To compare against the original M3 settings, add `--policy m3`. The ML policy stays the same.

The `--suite` mode uses M4's held-out seeds (201–206) and outputs scenario-wise aggregate metrics; it does **not** tune parameters on these test traces. It is a **reproduction** of the experiment used in the term-paper draft, not independent new validation beyond it.

## Interpretation

A model's M4 pinball loss is a **prediction metric**; M5 measures actual simulated late-packet rate, mean additional buffer, p95 buffer, and total unavailable-packet rate. The prediction target exceedance rate (5.2% in your M4 output) is **not the same** as packet loss or late-packet rate.

These results are synthetic: they do not demonstrate acoustic audio quality, synchronization among musicians, or actual Wi-Fi/5G performance. Stronger M6 work would include more network models, realistic audio resampling/continuous playback, packet traces (DUST) and parameter robustness.

## Save to GitHub

```powershell
git add M5_Buffer_Integration.py README_M5.md
git commit -m "Implement M5 ML-based jitter buffer comparison"
git push
```

Do not upload `.venv` or generated `.joblib` files. The repository code should let someone reproduce the experiments by first running M4.
