"""Publication plot rendering for LLM OPD switching and parallel-runtime study."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RUN_ORDER = [
    "R1_full",
    "R2_partial",
    "R3_partial_to_full",
    "R4_full_to_partial",
]

RUN_BASE_STYLE: Dict[str, Dict[str, Any]] = {
    "R1_full": {"color": "#1d4ed8", "linestyle": "-", "marker": "o"},
    "R2_partial": {"color": "#059669", "linestyle": "-", "marker": "s"},
    "R3_partial_to_full": {"color": "#d97706", "linestyle": "--", "marker": "^"},
    "R4_full_to_partial": {"color": "#dc2626", "linestyle": "--", "marker": "D"},
}


def _build_run_style(manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    full_cap = int(manifest.get("full_max_tokens", 2048))
    part_cap = int(manifest.get("partial_max_tokens", 512))
    switch_step = int(manifest.get("switch_step", 150))
    labels = {
        "R1_full": f"R1 Full (L={full_cap})",
        "R2_partial": f"R2 Partial (L={part_cap})",
        "R3_partial_to_full": f"R3 Partial→Full @{switch_step}",
        "R4_full_to_partial": f"R4 Full→Partial @{switch_step}",
    }
    return {name: {**RUN_BASE_STYLE[name], "label": labels[name]} for name in RUN_ORDER}


def _rolling_mean(values: np.ndarray, window: int = 10) -> np.ndarray:
    """Compute causal trailing moving average for cleaner diagnostic curves."""
    if values.size == 0 or window <= 1:
        return values
    out = np.empty_like(values, dtype=np.float64)
    for idx in range(values.size):
        lo = max(0, idx - window + 1)
        out[idx] = float(np.mean(values[lo : idx + 1]))
    return out


RUN_STYLE: Dict[str, Dict[str, Any]] = _build_run_style({})


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _group_by_run(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for row in rows:
        name = str(row["run_name"])
        step = int(row["step"])
        grouped.setdefault(name, {})[step] = row
    return {
        name: [by_step[s] for s in sorted(by_step)] for name, by_step in grouped.items()
    }


def _render_switching_overview(
    eval_by_run: Dict[str, List[Dict[str, Any]]],
    step_by_run: Dict[str, List[Dict[str, Any]]],
    warmstart: Dict[str, Any],
    manifest: Dict[str, Any],
    output_path: Path,
) -> None:
    """Render 4-panel Fig. 9 switching overview (step, wall-clock, tokens/step, KL)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.6), dpi=300)
    ax_step, ax_time, ax_tokstep, ax_kl = axes.flat

    teacher_acc = warmstart.get("teacher_math500_acc")
    w0_acc = warmstart.get("w0_math500_acc")
    full_cap = int(manifest.get("full_max_tokens", 2048))
    part_cap = int(manifest.get("partial_max_tokens", 512))
    switch_step = int(manifest.get("switch_step", 150))
    n_steps = int(manifest.get("total_steps", 250))
    seed = int(manifest.get("seed", 0))
    eval_samples = int(manifest.get("eval_samples", 4))
    kl_probe_size = int(manifest.get("kl_probe_size", 128))
    loss_mode = manifest.get("loss_mode", "sampled_rkl")
    run_style = _build_run_style(manifest)

    # Shared y-range for Panels A & B with headroom for top-right legend
    acc_los: List[float] = []
    acc_his: List[float] = []
    max_wall_h = 0.0
    max_kl_val = 0.0
    fork_points_step: List[Dict[str, Any]] = []
    fork_points_time: List[Dict[str, Any]] = []
    end_points_time: List[Dict[str, Any]] = []

    for ax in (ax_step, ax_time):
        if w0_acc is not None:
            w0_pct = 100.0 * float(w0_acc)
            acc_los.append(w0_pct)
            acc_his.append(w0_pct)
            ax.axhline(
                w0_pct,
                color="#64748b",
                linestyle="-.",
                linewidth=1.2,
                label=f"W0 warm start ({w0_pct:.1f}% eval)",
            )

    for run_name in RUN_ORDER:
        pts = eval_by_run.get(run_name, [])
        if not pts:
            continue
        style = run_style[run_name]
        steps = np.asarray([p["step"] for p in pts], dtype=np.float64)
        wall_h = np.asarray(
            [p["cum_train_wall_s"] / 3600.0 for p in pts], dtype=np.float64
        )
        acc = np.asarray([100.0 * p["math500_acc"] for p in pts], dtype=np.float64)
        acc_se = np.asarray([100.0 * p["math500_se"] for p in pts], dtype=np.float64)
        early_kl = np.asarray([p["early_kl"] for p in pts], dtype=np.float64)
        late_kl = np.asarray([p["late_kl"] for p in pts], dtype=np.float64)

        acc_los.append(float(np.min(acc - acc_se)))
        acc_his.append(float(np.max(acc + acc_se)))
        max_wall_h = max(max_wall_h, float(np.max(wall_h)))
        finite_kls = [
            float(v) for v in np.concatenate([early_kl, late_kl]) if np.isfinite(v)
        ]
        if finite_kls:
            max_kl_val = max(max_kl_val, max(finite_kls))

        common_kw = dict(
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.3,
            linewidth=2.0,
        )
        ax_step.plot(steps, acc, label=style["label"], **common_kw)
        ax_step.fill_between(
            steps, acc - acc_se, acc + acc_se, color=style["color"], alpha=0.11
        )
        ax_time.plot(wall_h, acc, label=style["label"], **common_kw)
        ax_time.fill_between(
            wall_h, acc - acc_se, acc + acc_se, color=style["color"], alpha=0.11
        )

        if run_name in {"R3_partial_to_full", "R4_full_to_partial"}:
            parent_color = (
                run_style["R2_partial"]["color"]
                if run_name == "R3_partial_to_full"
                else run_style["R1_full"]["color"]
            )
            parent_short = "R2" if run_name == "R3_partial_to_full" else "R1"
            child_short = "R3" if run_name == "R3_partial_to_full" else "R4"
            fork_points_step.append(
                {
                    "x": float(steps[0]),
                    "y": float(acc[0]),
                    "edge": parent_color,
                    "text": f"{child_short} forks {parent_short}@{switch_step}",
                }
            )
            fork_points_time.append(
                {
                    "x": float(wall_h[0]),
                    "y": float(acc[0]),
                    "edge": parent_color,
                    "text": (
                        f"{child_short} forks {parent_short}@{switch_step} "
                        f"({wall_h[0]:.2f}h)"
                    ),
                    "name": run_name,
                }
            )

        end_points_time.append(
            {
                "x": float(wall_h[-1]),
                "y": float(acc[-1]),
                "color": style["color"],
                "name": run_name,
            }
        )

        ax_kl.plot(
            steps,
            early_kl,
            color=style["color"],
            linestyle=":",
            marker=style["marker"],
            markersize=3.4,
            linewidth=1.4,
            alpha=0.85,
            label="_nolegend_",
        )
        ax_kl.plot(
            steps,
            late_kl,
            color=style["color"],
            linestyle="-",
            marker=style["marker"],
            markersize=4.1,
            linewidth=1.9,
            label="_nolegend_",
        )

    y_lo = max(0.0, min(acc_los) - 2.2) if acc_los else 50.0
    y_hi = max(max(acc_his) + 11.0, 80.5) if acc_his else 85.0

    # Panel A: Thinking Machines Fig. 9 Analog (Step-Axis Switching Test)
    ax_step.axvspan(0, switch_step, color="#f1f5f9", alpha=0.85, zorder=0)
    ax_step.axvline(
        switch_step,
        color="#475569",
        linestyle="--",
        linewidth=1.3,
        label=f"Switch @{switch_step}",
    )
    for idx, fp in enumerate(fork_points_step):
        ax_step.scatter(
            [fp["x"]],
            [fp["y"]],
            marker="*",
            s=190,
            facecolors="white",
            edgecolors=fp["edge"],
            linewidths=1.6,
            zorder=7,
            label="Fork checkpoint" if idx == 0 else "_nolegend_",
        )
    ax_step.set_ylim(y_lo, y_hi)
    if teacher_acc is not None:
        ax_step.text(
            0.02,
            0.96,
            f"↑ Teacher Qwen3-8B: {100.0 * float(teacher_acc):.1f}% (off-scale)",
            transform=ax_step.transAxes,
            fontsize=8.2,
            fontweight="bold",
            color="#1e293b",
            va="top",
        )
    ax_step.text(
        0.02,
        0.87,
        f"Steps 0–{switch_step}: R3=R2, R4=R1 (shared weights)",
        transform=ax_step.transAxes,
        fontsize=7.6,
        color="#475569",
        va="top",
    )
    ax_step.set_title(
        "A. Accuracy vs. Optimizer Step (Thinking Machines Fig. 9 Analog)"
    )
    ax_step.set_xlabel(f"Optimizer Step (all 4 arms run {n_steps} total steps)")
    ax_step.set_ylabel("MATH-500 Pass@1 Accuracy (% ± 1 SE)")
    ax_step.grid(True, alpha=0.25)
    ax_step.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.95)

    # Panel B: Accuracy vs Wall-Clock Time
    for idx, fp in enumerate(fork_points_time):
        ax_time.scatter(
            [fp["x"]],
            [fp["y"]],
            marker="*",
            s=190,
            facecolors="white",
            edgecolors=fp["edge"],
            linewidths=1.6,
            zorder=7,
            label="Fork checkpoint" if idx == 0 else "_nolegend_",
        )
        if fp["name"] == "R3_partial_to_full":
            y_text = (max(acc_his) + 1.4) if acc_his else fp["y"] + 6.0
            x_text = max(0.02, fp["x"] - 0.22)
        else:
            y_text = fp["y"] - 4.0
            x_text = max(0.02, fp["x"] - 0.26)
        ax_time.annotate(
            fp["text"],
            xy=(fp["x"], fp["y"]),
            xytext=(x_text, y_text),
            fontsize=7.1,
            color="#334155",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=fp["edge"], lw=0.9),
            zorder=8,
        )
    for ep in end_points_time:
        ax_time.annotate(
            f"{ep['x']:.2f}h",
            xy=(ep["x"], ep["y"]),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold",
            color=ep["color"],
            va="center",
        )
    ax_time.set_ylim(y_lo, y_hi)
    if max_wall_h > 0:
        ax_time.set_xlim(-0.04, max_wall_h * 1.13)
    if teacher_acc is not None:
        ax_time.text(
            0.02,
            0.96,
            f"↑ Teacher Qwen3-8B: {100.0 * float(teacher_acc):.1f}% (off-scale)",
            transform=ax_time.transAxes,
            fontsize=8.2,
            fontweight="bold",
            color="#1e293b",
            va="top",
        )
    ax_time.text(
        0.02,
        0.88,
        f"All arms={n_steps} steps;\nendpoints differ by step cost (C)",
        transform=ax_time.transAxes,
        fontsize=7.5,
        color="#475569",
        va="top",
    )
    ax_time.set_title("B. Accuracy vs. Training Wall-Clock Time (Eval Excluded)")
    ax_time.set_xlabel("Cumulative Training Wall-Clock (GPU-hours, eval excluded)")
    ax_time.set_ylabel("MATH-500 Pass@1 Accuracy (% ± 1 SE)")
    ax_time.grid(True, alpha=0.25)
    ax_time.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.95)

    # Panel C: Supervised Tokens per Step (explains Panel B's staggered x-extents)
    ax_tokstep.axvspan(0, switch_step, color="#f1f5f9", alpha=0.85, zorder=0)
    ax_tokstep.axvline(
        switch_step,
        color="#475569",
        linestyle="--",
        linewidth=1.3,
        label=f"Switch @{switch_step}",
    )
    max_tok_k = 0.0
    plotted_tok_step = False
    for run_name in RUN_ORDER:
        rows = step_by_run.get(run_name, [])
        tok_rows = [r for r in rows if "n_supervised_tokens" in r]
        if not tok_rows:
            continue
        plotted_tok_step = True
        style = run_style[run_name]
        steps = np.asarray([r["step"] for r in tok_rows], dtype=np.float64)
        tok_k = np.asarray(
            [float(r["n_supervised_tokens"]) / 1000.0 for r in tok_rows],
            dtype=np.float64,
        )
        smooth_k = _rolling_mean(tok_k, window=5)
        max_tok_k = max(max_tok_k, float(np.max(smooth_k)))
        ax_tokstep.plot(
            steps,
            smooth_k,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            label=style["label"],
        )
        if run_name in {"R1_full", "R2_partial"} and "t_total_step_s" in tok_rows[-1]:
            mean_k = float(np.mean(tok_k[-min(50, len(tok_k)) :]))
            mean_s = float(
                np.mean(
                    [r["t_total_step_s"] for r in tok_rows[-min(50, len(tok_rows)) :]]
                )
            )
            ax_tokstep.annotate(
                f"{mean_k:.1f}K · {mean_s:.1f}s/step",
                xy=(float(steps[-1]), float(smooth_k[-1])),
                xytext=(-4, 6 if run_name == "R1_full" else -12),
                textcoords="offset points",
                ha="right",
                fontsize=7.3,
                fontweight="bold",
                color=style["color"],
            )

    collapse_step: Any = None
    for parent_name in ("R1_full", "R2_partial"):
        for pt in eval_by_run.get(parent_name, []):
            if float(pt.get("finish_rate", 1.0)) < 0.01:
                step_val = int(pt["step"])
                collapse_step = (
                    step_val if collapse_step is None else min(collapse_step, step_val)
                )
                break
    if collapse_step is not None and plotted_tok_step:
        ax_tokstep.axvline(
            collapse_step, color="#dc2626", linestyle=":", linewidth=1.1, alpha=0.85
        )
        ax_tokstep.annotate(
            f"EOS collapse (75%→0% by step {collapse_step})\n"
            f"L={full_cap} rollouts hit cap",
            xy=(collapse_step, max_tok_k * 0.45 if max_tok_k > 0 else 25.0),
            xytext=(collapse_step + 6, max_tok_k * 0.22 if max_tok_k > 0 else 12.0),
            fontsize=7.3,
            color="#991b1b",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
        )
    if max_tok_k > 0:
        ax_tokstep.set_ylim(0, max_tok_k * 1.45)
    ax_tokstep.set_title("C. Supervised Tokens per Step (Why Panel B Endpoints Differ)")
    ax_tokstep.set_xlabel("Optimizer Step")
    ax_tokstep.set_ylabel("Tokens / Step (K, 5-step avg)")
    ax_tokstep.grid(True, alpha=0.25)
    tok_handles, tok_labels = ax_tokstep.get_legend_handles_labels()
    if tok_handles:
        ax_tokstep.legend(
            tok_handles,
            tok_labels,
            loc="upper right",
            ncol=2,
            fontsize=6.9,
            framealpha=0.95,
        )

    # Panel D: Early vs Late Reverse KL with clean 6-item 2-col proxy legend
    ax_kl.axvspan(0, switch_step, color="#f1f5f9", alpha=0.85, zorder=0)
    ax_kl.axvline(
        switch_step, color="#475569", linestyle="--", linewidth=1.3, label="_nolegend_"
    )
    kl_hi = max(0.36, max_kl_val * 1.24) if max_kl_val > 0 else 0.36
    ax_kl.set_ylim(0.02, kl_hi)
    ax_kl.set_title(
        f"D. Early (0–{part_cap - 1}) vs. Late ({part_cap}+) Reverse KL "
        f"({kl_probe_size} Probes, T=1.0)"
    )
    ax_kl.set_xlabel("Optimizer Step")
    ax_kl.set_ylabel("Mean Reverse KL (nats/token)")
    ax_kl.grid(True, alpha=0.25)
    kl_proxy_handles = [
        Line2D(
            [0], [0], color=run_style[rn]["color"], lw=2.2, label=run_style[rn]["label"]
        )
        for rn in RUN_ORDER
        if eval_by_run.get(rn)
    ] + [
        Line2D(
            [0],
            [0],
            color="#334155",
            linestyle=":",
            lw=1.7,
            label=f"Dotted: pos 0–{part_cap - 1} (both caps)",
        ),
        Line2D(
            [0],
            [0],
            color="#334155",
            linestyle="-",
            lw=2.0,
            label=f"Solid: pos {part_cap}+ (Full cap only)",
        ),
    ]
    if kl_proxy_handles:
        ax_kl.legend(
            handles=kl_proxy_handles,
            loc="upper right",
            ncol=2,
            fontsize=6.8,
            framealpha=0.95,
        )
    ax_kl.text(
        0.98,
        0.37,
        f"Note: R2 late-token KL tracks R1\ndespite never training on pos {part_cap}+",
        transform=ax_kl.transAxes,
        ha="right",
        va="center",
        fontsize=7.3,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.9),
    )

    fig.suptitle(
        "LLM On-Policy Distillation Switching Pilot: "
        f"Full (L={full_cap}) vs. Parallel Partial (L={part_cap})\n"
        f"Teacher: Qwen3-8B (non-thinking) -> Student: Qwen3-1.7B-Base "
        f"(Full FT, {loss_mode}) | MATH-500 ({eval_samples} samples/prob, seed={seed})",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.01,
        0.008,
        f"How to read: Every arm runs {n_steps} optimizer steps. R3/R4 fork R2/R1 at "
        f"step {switch_step} (★) and share their parent's weights through step "
        f"{switch_step}.\n"
        "Panel A shows the step-axis switching test (Thinking Machines Fig. 9 analog); "
        "Panel B re-times the same points by training wall-clock; endpoints differ "
        "because step cost differs (Panel C). Shaded bands = ±1 SE.",
        fontsize=7.8,
        color="#334155",
        va="bottom",
    )
    fig.tight_layout(rect=[0, 0.065, 1, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _render_runtime_breakdown(
    benchmark: Dict[str, Any],
    step_by_run: Dict[str, List[Dict[str, Any]]],
    manifest: Dict[str, Any],
    output_path: Path,
) -> None:
    """Render 3-panel runtime speedup, phase cost, and rollout length distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=300)
    ax_spd, ax_brk, ax_len = axes

    bench_rows = sorted(
        benchmark.get("lengths", []), key=lambda r: int(r["max_tokens_cap"])
    )
    full_cap = int(manifest.get("full_max_tokens", 2048))
    target_tok = int(manifest.get("target_tokens_per_step", 32768))
    seed = int(manifest.get("seed", 0))
    if bench_rows:
        caps = [str(r["max_tokens_cap"]) for r in bench_rows]
        x = np.arange(len(caps))
        speedups = [float(r["speedup_vs_full"]) for r in bench_rows]
        tok_s = [float(r["effective_tok_per_s"]) for r in bench_rows]
        bars = ax_spd.bar(
            x, speedups, width=0.52, color=["#059669", "#10b981", "#3b82f6", "#1d4ed8"]
        )
        ax_spd.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0)
        ax_spd.set_xticks(x)
        ax_spd.set_xticklabels([f"L={c}" for c in caps])
        ax_spd.set_ylabel(f"Speedup vs. Full L={full_cap} (×)")
        ax_spd.set_title(
            f"A. Step-0 Controlled Speedup (~{target_tok // 1000}K tok/step)"
        )
        ax_spd.grid(True, axis="y", alpha=0.25)
        for bar, spd, ts in zip(bars, speedups, tok_s):
            ax_spd.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.04,
                f"{spd:.2f}×\n({ts:.0f} tok/s)",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax_spd.set_ylim(0, max(speedups) * 1.28)

        # Panel C: Length percentiles across Step-0 caps (move trunc into tick labels)
        p50s = [float(r["p50_len"]) for r in bench_rows]
        means = [float(r["mean_len"]) for r in bench_rows]
        p95s = [float(r["p95_len"]) for r in bench_rows]
        caps_int = [int(r["max_tokens_cap"]) for r in bench_rows]
        truncs = [100.0 * float(r["trunc_rate"]) for r in bench_rows]
        ax_len.plot(x, p50s, "o-", label="Median (p50)", color="#0284c7", linewidth=2)
        ax_len.plot(x, means, "s--", label="Mean", color="#059669", linewidth=1.8)
        ax_len.plot(x, p95s, "^-", label="p95 Stragglers", color="#dc2626", linewidth=2)
        ax_len.plot(
            x,
            caps_int,
            marker="_",
            markersize=16,
            markeredgewidth=2.0,
            linestyle="None",
            color="#475569",
            label="Cap L",
        )
        ax_len.set_ylim(0, max(caps_int) * 1.15)
        ax_len.set_xticks(x)
        ax_len.set_xticklabels(
            [f"L={c}\n(trunc {tr:.0f}%)" for c, tr in zip(caps, truncs)], fontsize=8.0
        )
        ax_len.set_ylabel("Generated Response Tokens")
        ax_len.set_title("C. Step-0 Rollout Lengths & Truncation")
        ax_len.grid(True, alpha=0.25)
        ax_len.legend(fontsize=8, loc="upper left")

    # Panel B: Stacked per-step timing across Step-0 benchmark vs actual R1-R4 means
    labels_b: List[str] = []
    roll_vals: List[float] = []
    teach_vals: List[float] = []
    train_vals: List[float] = []
    sync_vals: List[float] = []
    bar_tok_k: List[Optional[float]] = []
    for r in bench_rows:
        labels_b.append(f"Bench\nL={r['max_tokens_cap']}")
        roll_vals.append(float(r["t_rollout_s"]))
        teach_vals.append(float(r["t_teacher_s"]))
        train_vals.append(float(r["t_train_s"]))
        sync_vals.append(float(r["t_sync_s"]))
        bar_tok_k.append(
            float(r["mean_tokens_per_step"]) / 1000.0
            if "mean_tokens_per_step" in r
            else None
        )
    short_bar_names = {
        "R1_full": "R1\nFull",
        "R2_partial": "R2\nPartial",
        "R3_partial_to_full": "R3\n(150–250\nFull)",
        "R4_full_to_partial": "R4\n(150–250\nPartial)",
    }
    for run_name in RUN_ORDER:
        rows = step_by_run.get(run_name, [])
        if not rows:
            continue
        labels_b.append(short_bar_names[run_name])
        roll_vals.append(float(np.mean([r["t_rollout_s"] for r in rows])))
        teach_vals.append(float(np.mean([r["t_teacher_s"] for r in rows])))
        train_vals.append(float(np.mean([r["t_train_s"] for r in rows])))
        sync_vals.append(float(np.mean([r["t_sync_s"] for r in rows])))
        bar_tok_k.append(
            float(np.mean([r["n_supervised_tokens"] for r in rows])) / 1000.0
            if "n_supervised_tokens" in rows[0]
            else None
        )

    if labels_b:
        xb = np.arange(len(labels_b))
        r_arr = np.asarray(roll_vals)
        te_arr = np.asarray(teach_vals)
        tr_arr = np.asarray(train_vals)
        sy_arr = np.asarray(sync_vals)
        totals = r_arr + te_arr + tr_arr + sy_arr
        ax_brk.bar(xb, r_arr, width=0.58, label="vLLM Rollout", color="#2563eb")
        ax_brk.bar(
            xb, te_arr, width=0.58, bottom=r_arr, label="Teacher Score", color="#f59e0b"
        )
        ax_brk.bar(
            xb,
            tr_arr,
            width=0.58,
            bottom=r_arr + te_arr,
            label="Student Train",
            color="#10b981",
        )
        ax_brk.bar(
            xb,
            sy_arr,
            width=0.58,
            bottom=r_arr + te_arr + tr_arr,
            label="Weight Sync",
            color="#8b5cf6",
        )
        if bench_rows and len(labels_b) > len(bench_rows):
            ax_brk.axvline(
                len(bench_rows) - 0.5, color="#94a3b8", linestyle=":", linewidth=1.2
            )
        for xi, tot_s, tk in zip(xb, totals, bar_tok_k):
            if tk is not None:
                ax_brk.text(
                    xi,
                    tot_s + 0.35,
                    f"{tk:.0f}K",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#334155",
                )
        ax_brk.set_xticks(xb)
        ax_brk.set_xticklabels(labels_b, fontsize=7.0)
        ax_brk.set_ylabel("Mean Seconds per Step")
        ax_brk.set_title("B. Per-Phase Wall-Clock Breakdown (Bench vs. Run Means)")
        ax_brk.set_ylim(0, float(np.max(totals)) * 1.32)
        ax_brk.grid(True, axis="y", alpha=0.25)
        ax_brk.legend(fontsize=7.2, ncol=2, loc="upper right", framealpha=0.95)

    tok_means = [
        float(np.mean([r["n_supervised_tokens"] for r in step_by_run[rn]]))
        for rn in RUN_ORDER
        if step_by_run.get(rn) and "n_supervised_tokens" in step_by_run[rn][0]
    ]
    actual_tok_str = f" (actual mean {np.mean(tok_means):,.0f})" if tok_means else ""
    fig.suptitle(
        "Runtime & Parallel Partial-Sequence Speedup Analysis\n"
        f"Step-0 Benchmark: Matched ~{target_tok:,} tok/step | Training Runs (R1–R4): "
        f"Actual tok/step{actual_tok_str} | Qwen3-8B -> Qwen3-1.7B-Base (seed={seed})",
        fontsize=10.8,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.01,
        0.01,
        "How to read: Panel A compares Step-0 matched-budget throughput at fixed W0 "
        "weights.\n"
        "Panel B splits per-step time across phases (above bars = mean K tok/step; "
        "R3/R4 average post-switch steps only). Panel C shows Step-0 length tails "
        "against cap L.",
        fontsize=7.6,
        color="#334155",
        va="bottom",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _render_diagnostics(
    step_by_run: Dict[str, List[Dict[str, Any]]],
    eval_by_run: Dict[str, List[Dict[str, Any]]],
    manifest: Dict[str, Any],
    output_path: Path,
) -> None:
    """Render 2x2 sync MAE, batch reverse KL, throughput, and eval finish figure."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=300)
    ax_sync, ax_rkl, ax_tput, ax_fin = axes.flat
    run_style = _build_run_style(manifest)
    seed = int(manifest.get("seed", 0))
    switch_step = int(manifest.get("switch_step", 150))
    full_cap = int(manifest.get("full_max_tokens", 2048))
    part_cap = int(manifest.get("partial_max_tokens", 512))

    max_mae = 0.0
    max_rkl = 0.0
    tputs_all: List[float] = []
    post50_full: List[float] = []
    post50_part: List[float] = []

    for ax in (ax_sync, ax_rkl, ax_tput, ax_fin):
        ax.axvspan(0, switch_step, color="#f1f5f9", alpha=0.85, zorder=0)
        ax.axvline(
            switch_step,
            color="#475569",
            linestyle="--",
            linewidth=1.2,
            label="_nolegend_",
        )

    for run_name in RUN_ORDER:
        rows = step_by_run.get(run_name, [])
        if rows:
            style = run_style[run_name]
            steps = np.asarray([r["step"] for r in rows], dtype=np.float64)
            sync_mae = np.asarray(
                [r["logprob_sync_mae"] for r in rows], dtype=np.float64
            )
            rkl = np.asarray([r["mean_rkl"] for r in rows], dtype=np.float64)
            tput = np.asarray(
                [r["effective_tok_per_s"] for r in rows], dtype=np.float64
            )
            max_mae = max(max_mae, float(np.max(sync_mae)))
            max_rkl = max(max_rkl, float(np.max(rkl)))
            tputs_all.extend(tput.tolist())
            for r in rows:
                if int(r["step"]) >= 50:
                    if r.get("mode") == "full" or run_name in {
                        "R1_full",
                        "R3_partial_to_full",
                    }:
                        post50_full.append(float(r["effective_tok_per_s"]))
                    else:
                        post50_part.append(float(r["effective_tok_per_s"]))

            raw_kw = dict(
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.0,
                alpha=0.25,
                label="_nolegend_",
            )
            smooth_kw = dict(
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=2.0,
                label=style["label"],
            )
            for ax, arr in (
                (ax_sync, sync_mae),
                (ax_rkl, rkl),
                (ax_tput, tput),
            ):
                ax.plot(steps, arr, **raw_kw)
                ax.plot(steps, _rolling_mean(arr, window=10), **smooth_kw)

        e_pts = eval_by_run.get(run_name, [])
        if e_pts:
            style = run_style[run_name]
            e_steps = np.asarray([p["step"] for p in e_pts], dtype=np.float64)
            fin = np.asarray(
                [100.0 * p["finish_rate"] for p in e_pts], dtype=np.float64
            )
            ax_fin.plot(
                e_steps,
                fin,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=4.0,
                linewidth=1.9,
                label=style["label"],
            )

    ax_sync.set_ylim(0, max(0.022, max_mae * 1.55))
    ax_sync.text(
        0.02,
        0.95,
        f"Limit: 0.05 (off-scale) · max observed = {max_mae:.4f}",
        transform=ax_sync.transAxes,
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color="#1e293b",
    )
    ax_sync.set_title("A. Weight-Sync Fidelity (|vLLM - HF| Logprob MAE)")
    ax_sync.set_xlabel("Optimizer Step")
    ax_sync.set_ylabel("Mean Abs. Logprob Diff")
    ax_sync.grid(True, alpha=0.25)
    ax_sync.legend(fontsize=7.1, ncol=2, loc="upper right", framealpha=0.95)

    ax_rkl.set_ylim(0.02, max(0.38, max_rkl * 1.25))
    ax_rkl.text(
        0.98,
        0.08,
        f"R2/R4 higher: batches contain only pos 0–{part_cap - 1} (Fig 1D)",
        transform=ax_rkl.transAxes,
        ha="right",
        fontsize=7.3,
        color="#475569",
    )
    ax_rkl.set_title("B. Mean Batch Reverse KL (Student - Teacher)")
    ax_rkl.set_xlabel("Optimizer Step")
    ax_rkl.set_ylabel("Mean RKL (nats/tok)")
    ax_rkl.grid(True, alpha=0.25)
    ax_rkl.legend(fontsize=7.1, ncol=2, loc="upper right", framealpha=0.95)

    if tputs_all:
        ax_tput.set_ylim(min(tputs_all) * 0.85, max(tputs_all) * 1.24)
    if post50_full and post50_part:
        mf = float(np.mean(post50_full))
        mp = float(np.mean(post50_part))
        ax_tput.text(
            0.98,
            0.08,
            f"Step ≥50 mean: L={part_cap} {mp:,.0f} vs L={full_cap} {mf:,.0f} tok/s "
            f"({mp / max(1.0, mf):.2f}×)",
            transform=ax_tput.transAxes,
            ha="right",
            fontsize=7.4,
            fontweight="bold",
            color="#1e293b",
        )
    ax_tput.set_title("C. Effective Supervised Throughput")
    ax_tput.set_xlabel("Optimizer Step")
    ax_tput.set_ylabel("Supervised Tokens / Second")
    ax_tput.grid(True, alpha=0.25)
    ax_tput.legend(fontsize=7.1, ncol=2, loc="upper right", framealpha=0.95)

    ax_fin.set_ylim(-3, 108)
    ax_fin.set_title(f"D. Natural Eval Finish Rate (<{full_cap} tok w/ \\boxed{{}})")
    ax_fin.set_xlabel("Optimizer Step")
    ax_fin.set_ylabel("Eval Finish Rate (%)")
    ax_fin.grid(True, alpha=0.25)
    if eval_by_run:
        ax_fin.legend(fontsize=7.1, ncol=2, loc="upper right", framealpha=0.95)
    ax_fin.text(
        0.98,
        0.10,
        "All 4 arms collapse toward 0% natural finish (hit cap)",
        transform=ax_fin.transAxes,
        ha="right",
        fontsize=7.3,
        color="#991b1b",
    )

    fig.suptitle(
        "OPD Training Health, Throughput & EOS-Completion Diagnostics | "
        f"Run {manifest.get('run_id', '')} | Qwen3-8B -> Qwen3-1.7B-Base (seed={seed})",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.01,
        0.008,
        "How to read: Thin traces = raw per-step metrics; thick curves = 10-step "
        "rolling means. "
        f"Dashed line marks step {switch_step} where R3/R4 fork R2/R1.",
        fontsize=7.7,
        color="#334155",
        va="bottom",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def render_all_plots(run_root: Path) -> List[Path]:
    """Generate all LLM OPD switching, runtime, and diagnostic plots."""
    run_root = Path(run_root)
    data_dir = run_root / "data/llm"
    plots_dir = run_root / "plots/llm"

    manifest_path = run_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    ws_path = data_dir / "warmstart_summary.json"
    warmstart = json.loads(ws_path.read_text()) if ws_path.is_file() else {}
    bench_path = data_dir / "step0_runtime_benchmark.json"
    benchmark = json.loads(bench_path.read_text()) if bench_path.is_file() else {}

    eval_rows = _load_jsonl(data_dir / "eval_metrics.jsonl")
    step_rows = _load_jsonl(data_dir / "step_metrics.jsonl")
    eval_by_run = _group_by_run(eval_rows)
    step_by_run = _group_by_run(step_rows)

    written: List[Path] = []
    if eval_by_run:
        p1 = plots_dir / "learning_curves/opd_switching_overview.png"
        _render_switching_overview(eval_by_run, step_by_run, warmstart, manifest, p1)
        written.append(p1)
    if benchmark or step_by_run:
        p2 = plots_dir / "runtime/parallel_speedup_breakdown.png"
        _render_runtime_breakdown(benchmark, step_by_run, manifest, p2)
        written.append(p2)
    if step_by_run:
        p3 = plots_dir / "diagnostics/sync_and_loss_health.png"
        _render_diagnostics(step_by_run, eval_by_run, manifest, p3)
        written.append(p3)
    return written
