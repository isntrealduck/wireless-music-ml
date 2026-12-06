# ML for low-latency wireless music performance — M4

A reproducible, exploratory model for predicting the **95th percentile of excess packet delay in the next 20-packet window**, using prior packet arrivals from the M3 simulator.

## Setup (Windows / VS Code terminal)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` in place of `python` for the commands below. VS Code: choose **Python: Select Interpreter** and select `.venv`.

## Execute

```powershell
python M3_Jitter_Buffer_Simulator.py --self-test
python M4_Train_Model.py --smoke-test
python M4_Train_Model.py
```

Results appear in `m4_outputs/` (the quick trial uses `m4_outputs_smoke/`).

- `m4_trained_model.joblib` — fitted model for M5 (not committed to Git by default)
- `m4_prediction_plot.png` — held-out prediction plot
- `m4_test_predictions.csv` — actual and predicted future q95 delays
- `m4_summary.json` — metrics, version, splits, and runtime

## Methods

The generator supplies four synthetic scenarios: stable, congestion spikes, shift, and wireless-like packet loss. Training seeds 1–8, validation 91–93, and held-out test 201–206 are distinct. Every feature is constructed from packets arriving no later than the decision time. The target uses the *following* 20 packets, which the model never sees as input. The model is a histogram gradient boosting regressor with 0.95 quantile loss.

Synthetic tests are **not** evidence of real Wi-Fi/5G operation, musician synchronization, or audio quality.

## Git

Run `git init`, `git add .`, `git commit -m "Implement M4 quantile-delay training"`, then add a remote after creating an empty repository in GitHub.
