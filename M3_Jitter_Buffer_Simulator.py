"""ELCE 462 / M3: reproducible synthetic packet-delay and jitter-buffer simulator.

This is a *deadline-proxy* experiment, NOT a real audio streaming engine.
Packet send/arrival clocks are perfectly aligned by construction. There is no ML
here: M3 compares a fixed buffer against a causal rolling-quantile buffer.

Requirements: pip install numpy matplotlib
Example:      python M3_Jitter_Buffer_Simulator.py --scenario spikes
Tests:        python M3_Jitter_Buffer_Simulator.py --self-test
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures, including when no GUI is available.
import matplotlib.pyplot as plt
import numpy as np


T_MS = 5.0             # Audio packetization interval (not necessarily a codec frame)
BASE_DELAY_MS = 5.0   # Simulated fixed one-way network delay floor
CONTROL_PACKETS = 20 # One buffer decision per 20 transmitted packets (100 ms)
B_MIN, B_MAX = 0.0, 25.0


def generate_trace(n: int, scenario: str, seed: int):
    """Generate synthetic one-way delays; all ranges are assumptions, not measured data."""
    rng = np.random.default_rng(seed)
    send_ms = np.arange(n) * T_MS
    # Positive, correlated excess delays: mildly varying baseline + short-term noise.
    q = np.zeros(n)
    innovations = rng.normal(0, 0.23, n)
    for i in range(1, n):
        q[i] = max(0.0, 0.90 * q[i - 1] + innovations[i])
    q += rng.uniform(0.0, 1.2, n)

    if scenario in ("spikes", "wireless"):
        # Repeat unpredictable congestion episodes, lasting 20-100 packets.
        for center in range(600, n, 1500):
            start = min(n, max(0, center + int(rng.integers(-150, 151))))
            end = min(n, start + int(rng.integers(25, 95)))
            q[start:end] += rng.uniform(10.0, 20.0)
    if scenario == "shift":
        q[n // 2:] += 8.0 + rng.uniform(0, 4, n - n // 2)

    lost = rng.random(n) < (0.005 if scenario == "wireless" else 0.0)
    delay_ms = BASE_DELAY_MS + q
    arrival_ms = send_ms + delay_ms
    arrival_ms[lost] = np.inf  # Genuinely dropped packets never arrive.
    return send_ms, arrival_ms, q, lost


def choose_buffers(send_ms, arrival_ms, q, lost, *,
                   fixed_ms=12.0, quantile=0.95, history=200,
                   margin_ms=2.0, initial_ms=8.0):
    """Choose B at each window start from packets already arrived by that time.

    Although q is known to the simulator, the policy only receives q for packets
    with arrival times <= the current window's decision time. No look-ahead.
    """
    n = len(send_ms)
    fixed = np.full(n, fixed_ms)
    adaptive = np.empty(n, dtype=float)
    arrival_order = np.argsort(arrival_ms, kind="stable")
    observed_q = deque(maxlen=history)
    pointer = 0

    for start in range(0, n, CONTROL_PACKETS):
        decision_time = send_ms[start]
        while pointer < n and arrival_ms[arrival_order[pointer]] <= decision_time:
            idx = int(arrival_order[pointer])
            if not lost[idx]:
                assert idx < start, "A future packet cannot arrive before it is sent."
                observed_q.append(float(q[idx]))
            pointer += 1

        if len(observed_q) < 20:
            selected = initial_ms
        else:
            selected = float(np.quantile(list(observed_q), quantile) + margin_ms)
        adaptive[start:min(n, start + CONTROL_PACKETS)] = np.clip(
            selected, B_MIN, B_MAX
        )
    return fixed, adaptive


def evaluate(buffer_ms, q, lost):
    received = ~lost
    late = received & (q > buffer_ms)  # play deadline = send + base delay + buffer
    unavailable = lost | late
    return {
        "mean_buffer_ms": float(np.mean(buffer_ms)),
        "p95_buffer_ms": float(np.percentile(buffer_ms, 95)),
        "late_received_pct": float(100 * late.sum() / max(1, received.sum())),
        "true_drop_pct": float(100 * lost.mean()),
        "total_unavailable_pct": float(100 * unavailable.mean()),
        "late_mask": late,
    }


def save_outputs(out: Path, scenario: str, seed: int, send, arrival, q, lost,
                 fixed, adaptive, fixed_result, adaptive_result):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "m3_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "mean_buffer_ms", "p95_buffer_ms",
                         "late_received_pct", "true_drop_pct", "total_unavailable_pct"])
        for name, res in (("Fixed", fixed_result), ("Adaptive quantile", adaptive_result)):
            writer.writerow([name] + [round(res[k], 5) for k in
                              ("mean_buffer_ms", "p95_buffer_ms", "late_received_pct",
                               "true_drop_pct", "total_unavailable_pct")])

    with (out / "m3_trace.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["packet", "send_ms", "arrival_ms", "excess_delay_ms", "dropped",
                         "fixed_buffer_ms", "adaptive_buffer_ms", "late_fixed", "late_adaptive"])
        for i in range(len(send)):
            writer.writerow([i, round(float(send[i]), 5),
                             "" if lost[i] else round(float(arrival[i]), 5),
                             round(float(q[i]), 5), int(lost[i]),
                             round(float(fixed[i]), 5), round(float(adaptive[i]), 5),
                             int(fixed_result["late_mask"][i]),
                             int(adaptive_result["late_mask"][i])])

    # Plot an illustrative section containing the first synthetic congestion burst.
    a = 350 if len(send) > 1100 else 0
    b = min(len(send), 1100)
    packet_idx = np.arange(a, b)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(packet_idx, BASE_DELAY_MS + q[a:b], linewidth=1, label="Network delay")
    ax.plot(packet_idx, BASE_DELAY_MS + fixed[a:b], linewidth=1.6,
            label="Fixed playout threshold")
    ax.plot(packet_idx, BASE_DELAY_MS + adaptive[a:b], linewidth=1.6,
            label="Adaptive playout threshold")
    ax.set(xlabel="Packet index", ylabel="Delay / threshold (ms)",
           title=f"M3 | Network delays and deadlines ({scenario}, seed={seed})")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "m3_delays_and_deadlines.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.8))
    windows = np.arange(0, len(send), CONTROL_PACKETS)
    ax.step(windows, fixed[windows], where="post", label="Fixed buffer")
    ax.step(windows, adaptive[windows], where="post", label="Adaptive buffer")
    ax.set(xlabel="Packet index", ylabel="Added buffering delay (ms)",
           title="M3 | Causal buffering decisions")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "m3_buffer_decisions.png", dpi=170)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    methods = ["Fixed", "Adaptive"]
    axs[0].bar(methods, [fixed_result["late_received_pct"],
                               adaptive_result["late_received_pct"]])
    axs[0].set(ylabel="Late packets among received (%)", title="Late packet rate")
    axs[1].bar(methods, [fixed_result["mean_buffer_ms"],
                               adaptive_result["mean_buffer_ms"]])
    axs[1].set(ylabel="Mean added buffering delay (ms)", title="Buffering cost")
    for ax in axs:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("M3 | Baseline comparison (illustrative simulation)")
    fig.tight_layout()
    fig.savefig(out / "m3_comparison.png", dpi=170)
    plt.close(fig)


def run_self_tests():
    send = np.arange(1000) * T_MS
    q = np.zeros(1000)
    lost = np.zeros(1000, dtype=bool)
    arrival = send + BASE_DELAY_MS
    fixed, adaptive = choose_buffers(send, arrival, q, lost)
    assert evaluate(fixed, q, lost)["late_received_pct"] == 0
    assert evaluate(adaptive, q, lost)["late_received_pct"] == 0

    q2 = np.linspace(0, 20, 1000)
    res_small = evaluate(np.full(1000, 3), q2, lost)
    res_large = evaluate(np.full(1000, 16), q2, lost)
    assert res_large["late_received_pct"] <= res_small["late_received_pct"]

    lost[100] = True
    assert evaluate(np.full(1000, 1000), q2, lost)["total_unavailable_pct"] > 0

    # Future perturbations must not alter buffer decisions in the unchanged prefix.
    lost[:] = False
    q1 = np.zeros(1000)
    q2 = q1.copy()
    q2[600:] = 20.0
    a1 = send + BASE_DELAY_MS + q1
    a2 = send + BASE_DELAY_MS + q2
    _, b1 = choose_buffers(send, a1, q1, lost)
    _, b2 = choose_buffers(send, a2, q2, lost)
    assert np.array_equal(b1[:600], b2[:600])
    print("PASS: zero jitter; buffer monotonicity; true drops; causal future perturbation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["stable", "spikes", "shift", "wireless"],
                        default="spikes")
    parser.add_argument("--packets", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("m3_results"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
        return
    if args.packets < 100:
        parser.error("--packets must be >= 100")
    send, arrival, q, lost = generate_trace(args.packets, args.scenario, args.seed)
    fixed, adaptive = choose_buffers(send, arrival, q, lost)
    fixed_result = evaluate(fixed, q, lost)
    adaptive_result = evaluate(adaptive, q, lost)
    save_outputs(args.out, args.scenario, args.seed, send, arrival, q, lost,
                 fixed, adaptive, fixed_result, adaptive_result)
    print(f"Scenario: {args.scenario} | Packets: {args.packets} | "
          f"Duration: {args.packets * T_MS / 1000:.1f} seconds")
    print("Method      Mean buffer  Late received   True drop   Unavailable")
    for name, r in (("Fixed", fixed_result), ("Adaptive", adaptive_result)):
        print(f"{name:<12}{r['mean_buffer_ms']:>8.2f} ms   "
              f"{r['late_received_pct']:>8.3f}%   "
              f"{r['true_drop_pct']:>8.3f}%   {r['total_unavailable_pct']:>8.3f}%")
    print(f"Saved CSV files and three graphs to: {args.out.resolve()}")
    print("NOTE: synthetic study only; fixed and adaptive settings are NOT yet tuned.")


if __name__ == "__main__":
    main()
