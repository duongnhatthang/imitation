"""CLI runner for minimal LLM OPD switching & parallel-runtime study."""

import argparse
import gc
import json
import math
import os
import random
import shutil
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from imitation.experiments.llm_opd.data import (
    MathExample,
    MathSplits,
    build_prompt_id_cache,
    load_and_split_math,
    verify_math_answer,
)
from imitation.experiments.llm_opd.engine import (
    StepMetrics,
    VLLMStudentSampler,
    _bf16_autocast,
    _build_right_padded_batch,
    compute_response_logprobs_from_logits,
    load_full_checkpoint_state,
    opd_train_step,
    save_full_checkpoint,
    score_teacher_logprobs,
)
from imitation.experiments.llm_opd.plots import render_all_plots

DEFAULT_TEACHER = "Qwen/Qwen3-8B"
DEFAULT_STUDENT = "Qwen/Qwen3-1.7B-Base"
STOP_TOKEN_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>


def format_duration(seconds: Optional[float]) -> str:
    """Format seconds into HH:MM:SS."""
    if seconds is None or math.isnan(seconds) or seconds < 0:
        return "unknown"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}-", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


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


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy, and Torch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_RUN_SEED_OFFSETS = {
    "R1_full": 1,
    "R2_partial": 2,
    "R3_partial_to_full": 3,
    "R4_full_to_partial": 4,
}


def _stable_run_offset(run_name: str) -> int:
    """Return a deterministic per-run seed offset across Python processes."""
    if run_name in _RUN_SEED_OFFSETS:
        return _RUN_SEED_OFFSETS[run_name]
    return int(zlib.crc32(run_name.encode("utf-8")) % 10000)


def update_status(
    run_root: Path,
    *,
    run_id: str,
    stage: str,
    detail: str,
    run_step: int = 0,
    run_total_steps: int = 0,
    campaign_done_steps: int = 0,
    campaign_total_steps: int = 0,
    run_eta_s: Optional[float] = None,
    campaign_eta_s: Optional[float] = None,
    sec_per_step: Optional[float] = None,
    effective_tok_s: Optional[float] = None,
    phase_times: Optional[Dict[str, float]] = None,
    latest_eval: Optional[Dict[str, Any]] = None,
    sync_mae: Optional[float] = None,
    peak_vram_gb: Optional[float] = None,
) -> None:
    """Atomically update status.txt and status.json for live zsh ETA tracking."""
    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload = {
        "updated_utc": now_utc,
        "run_id": run_id,
        "stage": stage,
        "detail": detail,
        "run_step": run_step,
        "run_total_steps": run_total_steps,
        "campaign_done_steps": campaign_done_steps,
        "campaign_total_steps": campaign_total_steps,
        "run_eta_s": run_eta_s,
        "run_eta": format_duration(run_eta_s),
        "campaign_eta_s": campaign_eta_s,
        "campaign_eta": format_duration(campaign_eta_s),
        "sec_per_step": sec_per_step,
        "effective_tok_s": effective_tok_s,
        "phase_times": phase_times or {},
        "latest_eval": latest_eval or {},
        "sync_mae": sync_mae,
        "peak_vram_gb": peak_vram_gb,
    }
    _atomic_write_text(run_root / "status.json", json.dumps(payload, indent=2) + "\n")

    run_pct = 100.0 * run_step / max(1, run_total_steps) if run_total_steps > 0 else 0.0
    camp_pct = (
        100.0 * campaign_done_steps / max(1, campaign_total_steps)
        if campaign_total_steps > 0
        else 0.0
    )
    lines = [
        f"RUN_ID: {run_id}",
        f"UPDATED_UTC: {now_utc}",
        f"STAGE: {stage}",
        f"DETAIL: {detail}",
        (
            f"ACTIVE_PROGRESS: {run_step}/{run_total_steps} ({run_pct:.1f}%) | "
            f"RUN_ETA: {format_duration(run_eta_s)}"
        ),
        (
            f"CAMPAIGN_PROGRESS: {campaign_done_steps}/{campaign_total_steps} "
            f"({camp_pct:.1f}%) | CAMPAIGN_ETA: {format_duration(campaign_eta_s)}"
        ),
    ]
    if sec_per_step is not None and effective_tok_s is not None:
        pt = phase_times or {}
        lines.append(
            f"SPEED: {sec_per_step:.2f}s/step | {effective_tok_s:.0f} tok/s "
            f"(roll={pt.get('roll', 0):.1f}s teach={pt.get('teach', 0):.1f}s "
            f"train={pt.get('train', 0):.1f}s sync={pt.get('sync', 0):.1f}s)"
        )
    if latest_eval:
        ev_run = latest_eval.get("run_name", "")
        ev_step = latest_eval.get("step", "?")
        ev_acc = 100.0 * latest_eval.get("math500_acc", 0.0)
        ev_se = 100.0 * latest_eval.get("math500_se", 0.0)
        ev_fin = 100.0 * latest_eval.get("finish_rate", 0.0)
        ekl = latest_eval.get("early_kl", 0.0)
        lkl = latest_eval.get("late_kl", 0.0)
        lines.append(
            f"LATEST_EVAL ({ev_run}@{ev_step}): "
            f"MATH-500={ev_acc:.1f}% (±{ev_se:.1f}%) | "
            f"Finish={ev_fin:.1f}% | KL(early={ekl:.4f}, late={lkl:.4f})"
        )
    if sync_mae is not None:
        lines.append(
            f"HEALTH: sync_mae={sync_mae:.5f} | peak_vram={peak_vram_gb or 0.0:.1f} GB"
        )
    _atomic_write_text(run_root / "status.txt", "\n".join(lines) + "\n")


def _load_canonical_tokenizer(teacher_model_name: str) -> Any:
    from transformers import AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 151643
    return tokenizer


def _load_hf_model(
    model_path: str,
    *,
    is_trainable: bool,
    eos_token_id: int,
    pad_token_id: int,
    device: torch.device,
) -> Any:
    from transformers import AutoModelForCausalLM  # type: ignore

    # FP32 master weights prevent AdamW underflow at lr=1e-6 (BF16 autocast forward)
    load_dtype = torch.float32 if is_trainable else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=load_dtype,
        attn_implementation="sdpa",
    )
    model.config.eos_token_id = int(eos_token_id)
    model.config.pad_token_id = int(pad_token_id)
    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.eos_token_id = [int(eos_token_id), int(pad_token_id)]
        model.generation_config.pad_token_id = int(pad_token_id)
    model.to(device)
    if is_trainable:
        model.gradient_checkpointing_enable()
        model.train()
    else:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
    return model


def evaluate_math500_with_sampler(
    sampler: VLLMStudentSampler,
    eval_examples: Sequence[MathExample],
    prompt_cache: Dict[str, List[int]],
    n_samples: int = 4,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Evaluate MATH-500 with problem-clustered standard error and finish rate."""
    from transformers import AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(sampler.tokenizer_path)
    prompt_ids = [prompt_cache[ex.problem_id] for ex in eval_examples]
    t0 = time.perf_counter()
    rollouts = sampler.generate(
        prompt_ids_list=prompt_ids,
        n_samples=n_samples,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop_token_ids=STOP_TOKEN_IDS,
        seed=seed,
        sleep_after=True,
    )
    t_eval = time.perf_counter() - t0

    per_problem_correct: List[List[float]] = [[] for _ in eval_examples]
    n_finished = 0
    n_truncated = 0
    lengths: List[int] = []

    for p_idx, resp_ids, finish in zip(
        rollouts.prompt_indices, rollouts.response_ids, rollouts.finish_reasons
    ):
        text = tokenizer.decode(resp_ids, skip_special_tokens=True)
        is_correct, has_boxed = verify_math_answer(text, eval_examples[p_idx].answer)
        per_problem_correct[p_idx].append(1.0 if is_correct else 0.0)
        lengths.append(len(resp_ids))
        if finish == "stop" and has_boxed:
            n_finished += 1
        if finish == "length":
            n_truncated += 1

    problem_means = np.asarray(
        [np.mean(vals) if vals else 0.0 for vals in per_problem_correct],
        dtype=np.float64,
    )
    acc = float(np.mean(problem_means))
    se = float(np.std(problem_means, ddof=1) / math.sqrt(len(problem_means)))
    total_samples = max(1, len(lengths))
    return {
        "math500_acc": acc,
        "math500_se": se,
        "finish_rate": float(n_finished / total_samples),
        "trunc_rate": float(n_truncated / total_samples),
        "mean_eval_len": float(np.mean(lengths)) if lengths else 0.0,
        "t_eval_s": float(t_eval),
    }


def measure_probe_early_late_kl(
    sampler: VLLMStudentSampler,
    student_model: Any,
    teacher_model: Any,
    probe_examples: Sequence[MathExample],
    prompt_cache: Dict[str, List[int]],
    pad_token_id: int,
    device: torch.device,
    early_cutoff: int = 512,
    max_tokens: int = 2048,
    micro_batch_size: int = 4,
    seed: int = 4321,
) -> Dict[str, float]:
    """Measure student-teacher reverse KL on early (0..511) vs late (512+) tokens."""
    prompt_ids = [prompt_cache[ex.problem_id] for ex in probe_examples]
    rollouts = sampler.generate(
        prompt_ids_list=prompt_ids,
        n_samples=1,
        max_tokens=max_tokens,
        temperature=1.0,
        top_p=1.0,
        stop_token_ids=STOP_TOKEN_IDS,
        seed=seed,
        sleep_after=True,
    )
    teacher_lps, _ = score_teacher_logprobs(
        teacher_model, rollouts, pad_token_id, device, micro_batch_size=micro_batch_size
    )
    student_lps, _ = score_teacher_logprobs(
        student_model, rollouts, pad_token_id, device, micro_batch_size=micro_batch_size
    )
    early_rkls: List[torch.Tensor] = []
    late_rkls: List[torch.Tensor] = []
    for s_lp, t_lp in zip(student_lps, teacher_lps):
        diff = s_lp - t_lp
        if diff.numel() > 0:
            early_rkls.append(diff[:early_cutoff])
        if diff.numel() > early_cutoff:
            late_rkls.append(diff[early_cutoff:])
    early_val = float(torch.cat(early_rkls).mean().item()) if early_rkls else 0.0
    late_val = float(torch.cat(late_rkls).mean().item()) if late_rkls else float("nan")
    n_late_tok = int(sum(t.numel() for t in late_rkls))
    return {
        "early_kl": early_val,
        "late_kl": late_val,
        "n_late_probe_tokens": n_late_tok,
    }


def stage_check(args: argparse.Namespace, run_root: Path) -> None:
    """Verify GPU sm_120, FP32 updates at lr=1e-6, and vLLM weight sync fidelity."""
    update_status(
        run_root,
        run_id=args.run_id,
        stage="check",
        detail="Verifying sm_120, FP32 updates, vLLM/HF logprob parity, and sync",
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for llm_opd check stage")
    cap = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    device = torch.device("cuda:0")
    tokenizer = _load_canonical_tokenizer(args.teacher_model)
    splits = load_and_split_math(seed=args.seed)
    sample_examples = splits.eval_500[:4]
    prompt_cache = build_prompt_id_cache(tokenizer, sample_examples)

    student = _load_hf_model(
        args.student_model,
        is_trainable=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)
    sampler = VLLMStudentSampler(
        args.student_model,
        args.teacher_model,
        seed=args.seed,
        gpu_memory_utilization=args.vllm_mem_util,
        max_model_len=args.full_max_tokens + 2048,
    )
    sampler.sleep(level=1)
    teacher = _load_hf_model(
        args.teacher_model,
        is_trainable=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )

    pre_weights_cpu = [p.detach().cpu().clone() for p in student.parameters()]

    t_sync = sampler.sync_weights(student)
    rollouts = sampler.generate(
        [prompt_cache[ex.problem_id] for ex in sample_examples],
        n_samples=1,
        max_tokens=128,
        temperature=1.0,
        top_p=1.0,
        stop_token_ids=STOP_TOKEN_IDS,
        seed=args.seed,
        sleep_after=True,
    )
    if args.loss_mode == "full_rkl":
        t_lps, t_teach = None, 0.0
    else:
        t_lps, t_teach = score_teacher_logprobs(
            teacher, rollouts, tokenizer.pad_token_id, device, micro_batch_size=2
        )
    metrics = opd_train_step(
        student_model=student,
        optimizer=optimizer,
        scheduler=None,
        rollouts=rollouts,
        teacher_logprobs=t_lps,
        teacher_model=teacher if args.loss_mode == "full_rkl" else None,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
        run_name="check",
        mode="check",
        step=1,
        max_tokens_cap=128,
        n_prompts=len(sample_examples),
        cum_supervised_tokens=0,
        cum_train_wall_s=0.0,
        t_sync_s=t_sync,
        t_teacher_s=t_teach,
        loss_mode=args.loss_mode,
        micro_batch_size=2,
    )

    moved_elems = 0
    total_elems = 0
    for pre_cpu, p in zip(pre_weights_cpu, student.parameters()):
        moved_elems += int(((p.detach().cpu() - pre_cpu).abs() > 0).sum().item())
        total_elems += int(p.numel())
    frac_moved = float(moved_elems / max(1, total_elems))

    t_sync_lr = sampler.sync_weights(student)
    rollouts_lr = sampler.generate(
        [prompt_cache[ex.problem_id] for ex in sample_examples],
        n_samples=1,
        max_tokens=32,
        temperature=1.0,
        top_p=1.0,
        stop_token_ids=STOP_TOKEN_IDS,
        seed=args.seed + 1,
        sleep_after=True,
    )
    s_lps_lr, _ = score_teacher_logprobs(
        student, rollouts_lr, tokenizer.pad_token_id, device, micro_batch_size=2
    )
    diffs_lr = [
        float((torch.as_tensor(v, device=device) - s).abs().mean().item())
        for v, s in zip(rollouts_lr.vllm_logprobs, s_lps_lr)
        if len(v) > 0
    ]
    post_lr_sync_mae = float(np.mean(diffs_lr)) if diffs_lr else 0.0

    # Throwaway amplified step to confirm vLLM logprobs move materially after sync
    for group in optimizer.param_groups:
        group["lr"] = 5e-4
    opd_train_step(
        student_model=student,
        optimizer=optimizer,
        scheduler=None,
        rollouts=rollouts,
        teacher_logprobs=t_lps,
        teacher_model=teacher if args.loss_mode == "full_rkl" else None,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
        run_name="check_amp",
        mode="check",
        step=2,
        max_tokens_cap=128,
        n_prompts=len(sample_examples),
        cum_supervised_tokens=0,
        cum_train_wall_s=0.0,
        t_sync_s=t_sync_lr,
        t_teacher_s=t_teach,
        loss_mode=args.loss_mode,
        micro_batch_size=2,
    )
    t_sync2 = sampler.sync_weights(student)
    rollouts2 = sampler.generate(
        [prompt_cache[ex.problem_id] for ex in sample_examples],
        n_samples=1,
        max_tokens=64,
        temperature=1.0,
        top_p=1.0,
        stop_token_ids=STOP_TOKEN_IDS,
        seed=args.seed + 2,
        sleep_after=True,
    )
    s_lps2, _ = score_teacher_logprobs(
        student, rollouts2, tokenizer.pad_token_id, device, micro_batch_size=2
    )
    diffs = [
        float((torch.as_tensor(v, device=device) - s).abs().mean().item())
        for v, s in zip(rollouts2.vllm_logprobs, s_lps2)
        if len(v) > 0
    ]
    post_sync_mae = float(np.mean(diffs)) if diffs else 0.0

    with torch.no_grad():
        for p, pre_cpu in zip(student.parameters(), pre_weights_cpu):
            p.copy_(pre_cpu.to(device=device, dtype=p.dtype))
    pre_s_lps2, _ = score_teacher_logprobs(
        student, rollouts2, tokenizer.pad_token_id, device, micro_batch_size=2
    )
    shift_diffs = [
        float((torch.as_tensor(v, device=device) - s_pre).abs().mean().item())
        for v, s_pre in zip(rollouts2.vllm_logprobs, pre_s_lps2)
        if len(v) > 0
    ]
    amplified_lp_shift = float(np.mean(shift_diffs)) if shift_diffs else 0.0

    sampler.close()
    del student, teacher, optimizer, pre_weights_cpu
    gc.collect()
    torch.cuda.empty_cache()

    if frac_moved <= 0.50:
        raise RuntimeError(
            "FP32 update check failed: "
            f"frac_weights_moved_at_lr={frac_moved:.4f} <= 0.50"
        )
    if post_lr_sync_mae >= 0.05:
        raise RuntimeError(
            "LR-step weight sync failed: "
            f"post_lr_sync_mae={post_lr_sync_mae:.5f} >= 0.05"
        )
    if post_sync_mae >= 0.05:
        raise RuntimeError(
            f"Weight sync check failed: post_sync_mae={post_sync_mae:.5f} >= 0.05"
        )
    if amplified_lp_shift <= 0.01:
        raise RuntimeError(
            "vLLM weights appear stale after sync: "
            f"shift={amplified_lp_shift:.5f} <= 0.01"
        )
    report = {
        "gpu_name": gpu_name,
        "compute_capability": list(cap),
        "frac_weights_moved_at_lr": frac_moved,
        "pre_step_sync_mae": metrics.logprob_sync_mae,
        "post_lr_sync_mae": post_lr_sync_mae,
        "post_step_sync_mae": post_sync_mae,
        "amplified_lp_shift": amplified_lp_shift,
        "t_sync_s": t_sync2,
        "peak_vram_gb": metrics.peak_vram_gb,
        "n_rollout_tokens": rollouts.n_supervised_tokens,
    }
    _atomic_write_text(
        run_root / "data/llm/check_report.json", json.dumps(report, indent=2) + "\n"
    )
    print("CHECK PASSED:", json.dumps(report))


def _run_sft_warmstart(
    student_model_name: str,
    tokenizer: Any,
    solutions: Sequence[Dict[str, Any]],
    output_ckpt_dir: Path,
    device: torch.device,
    lr: float = 1e-5,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 8,
) -> float:
    """Run 1-epoch SFT warm start over verified teacher solutions."""
    t0 = time.perf_counter()
    student = _load_hf_model(
        student_model_name,
        is_trainable=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )
    items = list(solutions)
    random.shuffle(items)
    batch_size = micro_batch_size * grad_accum_steps
    total_opt_steps = max(1, math.ceil(len(items) / batch_size))
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_opt_steps, eta_min=1e-6
    )

    student.train()
    for step_idx in range(total_opt_steps):
        chunk = items[step_idx * batch_size : (step_idx + 1) * batch_size]
        total_tok = sum(len(x["response_ids"]) for x in chunk)
        optimizer.zero_grad(set_to_none=True)
        for mb_start in range(0, len(chunk), micro_batch_size):
            mb = chunk[mb_start : mb_start + micro_batch_size]
            p_sub = [x["prompt_ids"] for x in mb]
            r_sub = [x["response_ids"] for x in mb]
            input_ids, attention_mask, p_lens = _build_right_padded_batch(
                p_sub, r_sub, tokenizer.pad_token_id, device
            )
            with _bf16_autocast(device):
                outputs = student(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                )
            lps = compute_response_logprobs_from_logits(outputs.logits, p_lens, r_sub)
            nll_sum = -torch.cat(lps).sum()
            (nll_sum / float(max(1, total_tok))).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

    output_ckpt_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(output_ckpt_dir))
    tokenizer.save_pretrained(str(output_ckpt_dir))
    del student, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return time.perf_counter() - t0


def stage_warmstart_gen(
    args: argparse.Namespace, run_root: Path, splits: MathSplits
) -> Dict[str, Any]:
    """Evaluate Teacher on MATH-500 and generate verified warm-start solutions."""
    ws_dir = run_root / "data/llm"
    sol_path = ws_dir / "warmstart_solutions.jsonl"
    teacher_path = ws_dir / "warmstart_teacher.json"
    if teacher_path.is_file() and sol_path.is_file() and not args.force:
        return json.loads(teacher_path.read_text())

    set_all_seeds(args.seed)
    tokenizer = _load_canonical_tokenizer(args.teacher_model)

    update_status(
        run_root,
        run_id=args.run_id,
        stage="warmstart_gen",
        detail="Generating teacher solutions & evaluating Teacher on MATH-500",
    )
    all_ws_and_eval = list(splits.warmstart_pool) + list(splits.eval_500)
    prompt_cache = build_prompt_id_cache(tokenizer, all_ws_and_eval)

    teacher_sampler = VLLMStudentSampler(
        args.teacher_model,
        args.teacher_model,
        seed=args.seed,
        gpu_memory_utilization=0.75,
        max_model_len=args.full_max_tokens + 2048,
    )
    teacher_eval = evaluate_math500_with_sampler(
        teacher_sampler,
        splits.eval_500,
        prompt_cache,
        n_samples=args.eval_samples,
        max_tokens=args.full_max_tokens,
        seed=args.seed + 10,
    )

    verified_solutions: List[Dict[str, Any]] = []
    if sol_path.is_file():
        sol_path.unlink()

    ws_prompts = [prompt_cache[ex.problem_id] for ex in splits.warmstart_pool]
    t_gen0 = time.perf_counter()
    rollouts = teacher_sampler.generate(
        ws_prompts,
        n_samples=1,
        max_tokens=args.full_max_tokens,
        temperature=0.6,
        top_p=0.95,
        stop_token_ids=STOP_TOKEN_IDS,
        seed=args.seed + 20,
        sleep_after=False,
    )
    for p_idx, resp_ids, finish in zip(
        rollouts.prompt_indices, rollouts.response_ids, rollouts.finish_reasons
    ):
        ex = splits.warmstart_pool[p_idx]
        text = tokenizer.decode(resp_ids, skip_special_tokens=True)
        is_correct, has_boxed = verify_math_answer(text, ex.answer)
        if is_correct and has_boxed and finish == "stop":
            row = {
                "problem_id": ex.problem_id,
                "prompt_ids": ws_prompts[p_idx],
                "response_ids": resp_ids,
                "response_text": text,
                "answer": ex.answer,
            }
            verified_solutions.append(row)
            if len(verified_solutions) >= args.warmstart_target:
                break

    if len(verified_solutions) < args.warmstart_target:
        # Second pass at higher diversity on unsolved warmstart problems
        seen_ids = {s["problem_id"] for s in verified_solutions}
        unseen_ex = [
            ex for ex in splits.warmstart_pool if ex.problem_id not in seen_ids
        ]
        need = args.warmstart_target - len(verified_solutions)
        extra_ex = unseen_ex[: min(len(unseen_ex), need * 2)]
        if extra_ex:
            extra_rollouts = teacher_sampler.generate(
                [prompt_cache[ex.problem_id] for ex in extra_ex],
                n_samples=1,
                max_tokens=args.full_max_tokens,
                temperature=0.7,
                top_p=0.95,
                stop_token_ids=STOP_TOKEN_IDS,
                seed=args.seed + 21,
                sleep_after=False,
            )
            for p_idx, resp_ids, finish in zip(
                extra_rollouts.prompt_indices,
                extra_rollouts.response_ids,
                extra_rollouts.finish_reasons,
            ):
                ex = extra_ex[p_idx]
                if ex.problem_id in seen_ids:
                    continue
                text = tokenizer.decode(resp_ids, skip_special_tokens=True)
                is_correct, has_boxed = verify_math_answer(text, ex.answer)
                if is_correct and has_boxed and finish == "stop":
                    seen_ids.add(ex.problem_id)
                    verified_solutions.append(
                        {
                            "problem_id": ex.problem_id,
                            "prompt_ids": prompt_cache[ex.problem_id],
                            "response_ids": resp_ids,
                            "response_text": text,
                            "answer": ex.answer,
                        }
                    )
                    if len(verified_solutions) >= args.warmstart_target:
                        break

    t_teacher_gen_s = time.perf_counter() - t_gen0
    teacher_sampler.close()
    del teacher_sampler
    gc.collect()
    torch.cuda.empty_cache()

    for row in verified_solutions:
        _append_jsonl(sol_path, row)

    teacher_info = {
        "n_verified_solutions": len(verified_solutions),
        "t_teacher_gen_s": t_teacher_gen_s,
        "teacher_math500_acc": teacher_eval["math500_acc"],
        "teacher_math500_se": teacher_eval["math500_se"],
        "teacher_finish_rate": teacher_eval["finish_rate"],
    }
    _atomic_write_text(teacher_path, json.dumps(teacher_info, indent=2) + "\n")
    print("WARMSTART GEN:", json.dumps(teacher_info))
    return teacher_info


def stage_warmstart_sft(
    args: argparse.Namespace, run_root: Path, splits: MathSplits
) -> Dict[str, Any]:
    """Run 1-epoch SFT warm start from saved teacher solutions to produce W0."""
    del splits
    ws_dir = run_root / "data/llm"
    w0_dir = ws_dir / "checkpoints/W0"
    sol_path = ws_dir / "warmstart_solutions.jsonl"
    sft_path = ws_dir / "warmstart_sft.json"
    if (w0_dir / "config.json").is_file() and sft_path.is_file() and not args.force:
        return json.loads(sft_path.read_text())

    verified_solutions = _load_jsonl(sol_path)
    if not verified_solutions:
        raise RuntimeError("warmstart_solutions.jsonl missing; run warmstart_gen first")

    set_all_seeds(args.seed + 1)
    device = torch.device("cuda:0")
    tokenizer = _load_canonical_tokenizer(args.teacher_model)
    update_status(
        run_root,
        run_id=args.run_id,
        stage="warmstart_sft",
        detail=f"Training W0 SFT (1 epoch on {len(verified_solutions)} solutions)",
    )
    t_sft_s = _run_sft_warmstart(
        args.student_model,
        tokenizer,
        verified_solutions,
        w0_dir,
        device,
        lr=args.warmstart_lr,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=8,
    )
    sft_info = {"n_verified_solutions": len(verified_solutions), "t_sft_s": t_sft_s}
    _atomic_write_text(sft_path, json.dumps(sft_info, indent=2) + "\n")
    print("WARMSTART SFT:", json.dumps(sft_info))
    return sft_info


def stage_warmstart_eval(
    args: argparse.Namespace, run_root: Path, splits: MathSplits
) -> Dict[str, Any]:
    """Evaluate W0 on MATH-500 and write unified warmstart_summary.json."""
    ws_dir = run_root / "data/llm"
    w0_dir = ws_dir / "checkpoints/W0"
    teacher_path = ws_dir / "warmstart_teacher.json"
    sft_path = ws_dir / "warmstart_sft.json"
    summary_path = ws_dir / "warmstart_summary.json"
    if summary_path.is_file() and (w0_dir / "config.json").is_file() and not args.force:
        return json.loads(summary_path.read_text())
    if not (w0_dir / "config.json").is_file():
        raise RuntimeError("W0 checkpoint missing; run warmstart_sft first")
    if not teacher_path.is_file() or not sft_path.is_file():
        raise RuntimeError("Warmstart metadata missing; run warmstart_gen/sft first")

    teacher_info = json.loads(teacher_path.read_text())
    sft_info = json.loads(sft_path.read_text())

    set_all_seeds(args.seed + 2)
    tokenizer = _load_canonical_tokenizer(args.teacher_model)
    prompt_cache = build_prompt_id_cache(tokenizer, splits.eval_500)
    update_status(
        run_root,
        run_id=args.run_id,
        stage="warmstart_eval",
        detail="Evaluating W0 student checkpoint on MATH-500",
    )
    w0_sampler = VLLMStudentSampler(
        str(w0_dir),
        args.teacher_model,
        seed=args.seed,
        gpu_memory_utilization=0.50,
        max_model_len=args.full_max_tokens + 2048,
    )
    w0_eval = evaluate_math500_with_sampler(
        w0_sampler,
        splits.eval_500,
        prompt_cache,
        n_samples=args.eval_samples,
        max_tokens=args.full_max_tokens,
        seed=args.seed + 30,
    )
    w0_sampler.close()
    del w0_sampler
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "n_train_raw": splits.n_train_raw,
        "n_dedup_removed": splits.n_dedup_removed,
        "warmstart_pool_size": len(splits.warmstart_pool),
        "opd_pool_size": len(splits.opd_pool),
        "n_verified_solutions": int(teacher_info["n_verified_solutions"]),
        "t_teacher_gen_s": float(teacher_info["t_teacher_gen_s"]),
        "t_sft_s": float(sft_info["t_sft_s"]),
        "teacher_math500_acc": float(teacher_info["teacher_math500_acc"]),
        "teacher_math500_se": float(teacher_info["teacher_math500_se"]),
        "teacher_finish_rate": float(teacher_info["teacher_finish_rate"]),
        "w0_math500_acc": w0_eval["math500_acc"],
        "w0_math500_se": w0_eval["math500_se"],
        "w0_finish_rate": w0_eval["finish_rate"],
        "w0_mean_len": w0_eval["mean_eval_len"],
    }
    _atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
    print("WARMSTART SUMMARY:", json.dumps(summary))
    return summary


def stage_warmstart(
    args: argparse.Namespace, run_root: Path, splits: MathSplits
) -> Dict[str, Any]:
    """Generate 2,000 verified teacher answers, SFT W0, and eval Teacher + W0."""
    ws_dir = run_root / "data/llm"
    w0_dir = ws_dir / "checkpoints/W0"
    summary_path = ws_dir / "warmstart_summary.json"
    if summary_path.is_file() and (w0_dir / "config.json").is_file() and not args.force:
        return json.loads(summary_path.read_text())
    stage_warmstart_gen(args, run_root, splits)
    stage_warmstart_sft(args, run_root, splits)
    return stage_warmstart_eval(args, run_root, splits)


def stage_benchmark(
    args: argparse.Namespace, run_root: Path, splits: MathSplits
) -> Dict[str, Any]:
    """Run controlled Step-0 throughput & speedup benchmark across L_max values."""
    bench_path = run_root / "data/llm/step0_runtime_benchmark.json"
    if bench_path.is_file() and not args.force:
        return json.loads(bench_path.read_text())

    w0_dir = run_root / "data/llm/checkpoints/W0"
    if not (w0_dir / "config.json").is_file():
        raise RuntimeError("W0 checkpoint missing; run warmstart first")

    set_all_seeds(args.seed)
    device = torch.device("cuda:0")
    tokenizer = _load_canonical_tokenizer(args.teacher_model)
    prompt_cache = build_prompt_id_cache(tokenizer, splits.opd_pool)

    sampler = VLLMStudentSampler(
        str(w0_dir),
        args.teacher_model,
        seed=args.seed,
        gpu_memory_utilization=args.vllm_mem_util,
        max_model_len=args.full_max_tokens + 2048,
    )
    sampler.sleep(level=1)
    teacher = _load_hf_model(
        args.teacher_model,
        is_trainable=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )
    student = _load_hf_model(
        str(w0_dir),
        is_trainable=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)
    w0_weights = {k: v.detach().cpu() for k, v in student.state_dict().items()}

    bench_caps = [256, 512, 1024, 2048]
    results: List[Dict[str, Any]] = []

    for cap in bench_caps:
        cursor = 0
        update_status(
            run_root,
            run_id=args.run_id,
            stage="benchmark",
            detail=f"Benchmarking L={cap} at ~{args.target_tokens_per_step} tok/step",
        )
        # Reset weights cleanly so all caps benchmark the identical W0 policy
        student.load_state_dict({k: v.to(device) for k, v in w0_weights.items()})
        optimizer.state.clear()
        t_sync0 = sampler.sync_weights(student)

        probe_exs = [
            splits.opd_pool[(cursor + i) % len(splits.opd_pool)] for i in range(16)
        ]
        probe_roll = sampler.generate(
            [prompt_cache[ex.problem_id] for ex in probe_exs],
            n_samples=args.n_samples_per_prompt,
            max_tokens=cap,
            temperature=1.0,
            top_p=1.0,
            stop_token_ids=STOP_TOKEN_IDS,
            seed=args.seed + cap,
            sleep_after=True,
        )
        mean_probe_len = max(
            16.0, float(np.mean([len(r) for r in probe_roll.response_ids]))
        )
        n_rollouts_target = max(4, round(args.target_tokens_per_step / mean_probe_len))
        n_prompts = max(2, round(n_rollouts_target / args.n_samples_per_prompt))

        timed_rows: List[StepMetrics] = []
        n_bench_total = args.benchmark_warmup_steps + args.benchmark_timed_steps
        for b_idx in range(n_bench_total):
            exs = [
                splits.opd_pool[(cursor + i) % len(splits.opd_pool)]
                for i in range(n_prompts)
            ]
            cursor += n_prompts
            t_sync = sampler.sync_weights(student) if b_idx > 0 else t_sync0
            roll = sampler.generate(
                [prompt_cache[ex.problem_id] for ex in exs],
                n_samples=args.n_samples_per_prompt,
                max_tokens=cap,
                temperature=1.0,
                top_p=1.0,
                stop_token_ids=STOP_TOKEN_IDS,
                seed=args.seed + cap * 100 + b_idx,
                sleep_after=True,
            )
            if args.loss_mode == "full_rkl":
                t_lps, t_teach = None, 0.0
            else:
                t_lps, t_teach = score_teacher_logprobs(
                    teacher,
                    roll,
                    tokenizer.pad_token_id,
                    device,
                    micro_batch_size=args.micro_batch_size,
                )
            sm = opd_train_step(
                student_model=student,
                optimizer=optimizer,
                scheduler=None,
                rollouts=roll,
                teacher_logprobs=t_lps,
                teacher_model=teacher if args.loss_mode == "full_rkl" else None,
                pad_token_id=tokenizer.pad_token_id,
                device=device,
                run_name=f"bench_{cap}",
                mode=f"bench_{cap}",
                step=b_idx + 1,
                max_tokens_cap=cap,
                n_prompts=n_prompts,
                cum_supervised_tokens=0,
                cum_train_wall_s=0.0,
                t_sync_s=t_sync,
                t_teacher_s=t_teach,
                loss_mode=args.loss_mode,
                micro_batch_size=args.micro_batch_size,
            )
            if b_idx >= args.benchmark_warmup_steps:
                timed_rows.append(sm)

        tot_tok = sum(r.n_supervised_tokens for r in timed_rows)
        tot_time = sum(r.t_total_step_s for r in timed_rows)
        results.append(
            {
                "max_tokens_cap": cap,
                "calibrated_n_prompts": n_prompts,
                "n_rollouts_per_step": n_prompts * args.n_samples_per_prompt,
                "mean_tokens_per_step": float(tot_tok / len(timed_rows)),
                "t_rollout_s": float(np.mean([r.t_rollout_s for r in timed_rows])),
                "t_teacher_s": float(np.mean([r.t_teacher_s for r in timed_rows])),
                "t_train_s": float(np.mean([r.t_train_s for r in timed_rows])),
                "t_sync_s": float(np.mean([r.t_sync_s for r in timed_rows])),
                "t_total_step_s": float(
                    np.mean([r.t_total_step_s for r in timed_rows])
                ),
                "effective_tok_per_s": float(tot_tok / max(1e-6, tot_time)),
                "rollout_tok_per_s": float(
                    np.mean([r.rollout_tok_per_s for r in timed_rows])
                ),
                "mean_len": float(np.mean([r.mean_len for r in timed_rows])),
                "p50_len": float(np.mean([r.p50_len for r in timed_rows])),
                "p95_len": float(np.mean([r.p95_len for r in timed_rows])),
                "max_len": int(np.max([r.max_len for r in timed_rows])),
                "trunc_rate": float(np.mean([r.trunc_rate for r in timed_rows])),
                "peak_vram_gb": float(np.max([r.peak_vram_gb for r in timed_rows])),
            }
        )

    full_ref = next(r for r in results if r["max_tokens_cap"] == 2048)
    for row in results:
        row["speedup_vs_full"] = float(
            row["effective_tok_per_s"] / max(1e-6, full_ref["effective_tok_per_s"])
        )
        row["step_wall_ratio_vs_full"] = float(
            full_ref["t_total_step_s"] / max(1e-6, row["t_total_step_s"])
        )

    sampler.close()
    del student, teacher, optimizer, w0_weights
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "target_tokens_per_step": args.target_tokens_per_step,
        "n_samples_per_prompt": args.n_samples_per_prompt,
        "lengths": results,
    }
    _atomic_write_text(bench_path, json.dumps(payload, indent=2) + "\n")
    print("STEP0 BENCHMARK:", json.dumps(payload))
    return payload


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup over warmup_steps, then strictly constant LR."""

    def lr_lambda(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, float(step + 1) / float(warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _count_eval_steps(
    start_step: int, end_step: int, eval_every: int, switch_step: int
) -> List[int]:
    """Compute sorted evaluation steps aligned on global eval_every multiples."""
    return sorted(
        {
            s
            for s in range(start_step, end_step + 1)
            if s % eval_every == 0
            or s == start_step
            or s == end_step
            or s == switch_step
        }
    )


def _execute_opd_arm(
    *,
    run_name: str,
    mode: str,
    max_tokens_cap: int,
    n_prompts: int,
    start_step: int,
    end_step: int,
    init_ckpt_dir: Path,
    load_optimizer_state: bool,
    args: argparse.Namespace,
    run_root: Path,
    splits: MathSplits,
    prompt_cache: Dict[str, List[int]],
    tokenizer: Any,
    teacher: Any,
    student: Any,
    sampler: VLLMStudentSampler,
    step_timings_cal: Dict[str, float],
    campaign_done_base: int,
    campaign_total_steps: int,
    eval_time_cal_s: float,
    remaining_plan_specs: Sequence[Dict[str, Any]],
) -> float:
    """Execute one OPD arm from start_step to end_step with evals and ETA."""
    data_dir = run_root / "data/llm"
    ckpt_base = data_dir / "checkpoints" / run_name
    device = torch.device("cuda:0")

    set_all_seeds(args.seed + _stable_run_offset(run_name))
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = _build_lr_scheduler(optimizer, args.warmup_steps)

    latest_dir = ckpt_base / "latest"
    resuming_latest = (latest_dir / "trainer_state.pt").is_file() and not args.force
    if resuming_latest:
        state = load_full_checkpoint_state(
            latest_dir, student, optimizer, scheduler, device
        )
        step_cursor = int(state["step"])
        cum_tokens = int(state["cum_supervised_tokens"])
        cum_wall_s = float(state["cum_train_wall_s"])
        prompt_cursor = int(state["prompt_cursor"])
    elif load_optimizer_state:
        state = load_full_checkpoint_state(
            init_ckpt_dir, student, optimizer, scheduler, device
        )
        step_cursor = int(state["step"])
        cum_tokens = int(state["cum_supervised_tokens"])
        cum_wall_s = float(state["cum_train_wall_s"])
        prompt_cursor = int(state["prompt_cursor"])
    else:
        from transformers import AutoModelForCausalLM  # type: ignore

        loaded = AutoModelForCausalLM.from_pretrained(
            str(init_ckpt_dir), torch_dtype=torch.float32
        )
        student.load_state_dict(loaded.state_dict())
        del loaded
        step_cursor = start_step
        cum_tokens = 0
        cum_wall_s = 0.0
        prompt_cursor = 0

    eval_steps = _count_eval_steps(
        start_step, end_step, args.eval_every, args.switch_step
    )

    recent_step_times: List[float] = []
    latest_eval: Dict[str, Any] = {}

    def _run_eval_and_save(
        cur_step: int,
        opt: torch.optim.Optimizer,
        sched: torch.optim.lr_scheduler.LambdaLR,
        is_switch: bool = False,
    ) -> None:
        nonlocal latest_eval, eval_time_cal_s
        t_eval_start = time.perf_counter()
        sampler.sync_weights(student)
        m500 = evaluate_math500_with_sampler(
            sampler,
            splits.eval_500,
            prompt_cache,
            n_samples=args.eval_samples,
            max_tokens=args.full_max_tokens,
            seed=args.seed + 5000 + cur_step,
        )
        kl_res = measure_probe_early_late_kl(
            sampler,
            student,
            teacher,
            splits.kl_probe,
            prompt_cache,
            tokenizer.pad_token_id,
            device,
            early_cutoff=args.partial_max_tokens,
            max_tokens=args.full_max_tokens,
            micro_batch_size=args.micro_batch_size,
            seed=args.seed + 6000 + cur_step,
        )
        latest_eval = {
            "run_name": run_name,
            "mode": mode,
            "step": cur_step,
            "cum_supervised_tokens": cum_tokens,
            "cum_train_wall_s": cum_wall_s,
            **m500,
            **kl_res,
        }
        _append_jsonl(data_dir / "eval_metrics.jsonl", latest_eval)
        state_payload = {
            "step": cur_step,
            "cum_supervised_tokens": cum_tokens,
            "cum_train_wall_s": cum_wall_s,
            "prompt_cursor": prompt_cursor,
        }
        save_full_checkpoint(latest_dir, student, tokenizer, opt, sched, state_payload)
        if is_switch:
            save_full_checkpoint(
                ckpt_base / f"step_{cur_step}",
                student,
                tokenizer,
                opt,
                sched,
                state_payload,
            )
        eval_time_cal_s = time.perf_counter() - t_eval_start

    # Evaluate initial step (for forked runs R3/R4, reuse parent's exact step_150 eval)
    if not resuming_latest and start_step in eval_steps and not load_optimizer_state:
        update_status(
            run_root,
            run_id=args.run_id,
            stage=f"train:{run_name}",
            detail="Running step-0 evaluation",
            run_step=0,
            run_total_steps=end_step - start_step,
            campaign_done_steps=campaign_done_base,
            campaign_total_steps=campaign_total_steps,
        )
        _run_eval_and_save(
            start_step,
            optimizer,
            scheduler,
            is_switch=(start_step == args.switch_step),
        )
    elif not resuming_latest and load_optimizer_state:
        parent_evals = [
            r
            for r in _load_jsonl(data_dir / "eval_metrics.jsonl")
            if int(r["step"]) == start_step
            and (
                (run_name == "R3_partial_to_full" and r["run_name"] == "R2_partial")
                or (run_name == "R4_full_to_partial" and r["run_name"] == "R1_full")
            )
        ]
        if parent_evals:
            fork_eval = dict(parent_evals[-1])
            fork_eval["run_name"] = run_name
            fork_eval["mode"] = mode
            _append_jsonl(data_dir / "eval_metrics.jsonl", fork_eval)
            latest_eval = fork_eval

    run_total = end_step - start_step
    for cur_step in range(step_cursor + 1, end_step + 1):
        exs = [
            splits.opd_pool[(prompt_cursor + i) % len(splits.opd_pool)]
            for i in range(n_prompts)
        ]
        prompt_cursor += n_prompts

        t_sync = sampler.sync_weights(student)
        rollouts = sampler.generate(
            [prompt_cache[ex.problem_id] for ex in exs],
            n_samples=args.n_samples_per_prompt,
            max_tokens=max_tokens_cap,
            temperature=1.0,
            top_p=1.0,
            stop_token_ids=STOP_TOKEN_IDS,
            seed=args.seed + cur_step * 31 + (_stable_run_offset(run_name) % 997),
            sleep_after=True,
        )
        if args.loss_mode == "full_rkl":
            t_lps, t_teach = None, 0.0
        else:
            t_lps, t_teach = score_teacher_logprobs(
                teacher,
                rollouts,
                tokenizer.pad_token_id,
                device,
                micro_batch_size=args.micro_batch_size,
            )
        sm = opd_train_step(
            student_model=student,
            optimizer=optimizer,
            scheduler=scheduler,
            rollouts=rollouts,
            teacher_logprobs=t_lps,
            teacher_model=teacher if args.loss_mode == "full_rkl" else None,
            pad_token_id=tokenizer.pad_token_id,
            device=device,
            run_name=run_name,
            mode=mode,
            step=cur_step,
            max_tokens_cap=max_tokens_cap,
            n_prompts=n_prompts,
            cum_supervised_tokens=cum_tokens,
            cum_train_wall_s=cum_wall_s,
            t_sync_s=t_sync,
            t_teacher_s=t_teach,
            loss_mode=args.loss_mode,
            micro_batch_size=args.micro_batch_size,
        )
        cum_tokens = sm.cum_supervised_tokens
        cum_wall_s = sm.cum_train_wall_s
        _append_jsonl(data_dir / "step_metrics.jsonl", sm.to_dict())

        recent_step_times.append(sm.t_total_step_s)
        if len(recent_step_times) > 10:
            recent_step_times.pop(0)
        rolling_step_s = float(np.mean(recent_step_times))
        step_timings_cal[mode] = rolling_step_s

        if cur_step in eval_steps:
            _run_eval_and_save(
                cur_step,
                optimizer,
                scheduler,
                is_switch=(cur_step == args.switch_step),
            )

        done_in_run = cur_step - start_step
        rem_in_run = end_step - cur_step
        rem_evals_in_run = sum(1 for s in eval_steps if s > cur_step)
        run_eta_s = rem_in_run * rolling_step_s + rem_evals_in_run * eval_time_cal_s

        camp_done = campaign_done_base + done_in_run
        rem_full_steps = rem_in_run if mode == "full" else 0
        rem_partial_steps = rem_in_run if mode == "partial" else 0
        rem_evals_total = rem_evals_in_run
        for fut in remaining_plan_specs:
            fut_steps = int(fut["end"]) - int(fut["start"])
            if fut["mode"] == "full":
                rem_full_steps += fut_steps
            else:
                rem_partial_steps += fut_steps
            fut_evals = _count_eval_steps(
                int(fut["start"]), int(fut["end"]), args.eval_every, args.switch_step
            )
            if fut["load_opt"]:
                fut_evals = [s for s in fut_evals if s > int(fut["start"])]
            rem_evals_total += len(fut_evals)

        campaign_eta_s = (
            rem_full_steps * step_timings_cal["full"]
            + rem_partial_steps * step_timings_cal["partial"]
            + rem_evals_total * eval_time_cal_s
        )
        update_status(
            run_root,
            run_id=args.run_id,
            stage=f"train:{run_name}",
            detail=f"mode={mode} L={max_tokens_cap} n_prompts={n_prompts}",
            run_step=done_in_run,
            run_total_steps=run_total,
            campaign_done_steps=camp_done,
            campaign_total_steps=campaign_total_steps,
            run_eta_s=run_eta_s,
            campaign_eta_s=campaign_eta_s,
            sec_per_step=rolling_step_s,
            effective_tok_s=sm.effective_tok_per_s,
            phase_times={
                "roll": sm.t_rollout_s,
                "teach": sm.t_teacher_s,
                "train": sm.t_train_s,
                "sync": sm.t_sync_s,
            },
            latest_eval=latest_eval,
            sync_mae=sm.logprob_sync_mae,
            peak_vram_gb=sm.peak_vram_gb,
        )

    if latest_dir.exists():
        shutil.rmtree(latest_dir, ignore_errors=True)
    del optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return eval_time_cal_s


def stage_train(
    args: argparse.Namespace,
    run_root: Path,
    splits: MathSplits,
    bench_summary: Dict[str, Any],
) -> None:
    """Run R1_full, R2_partial, R3_partial_to_full, and R4_full_to_partial."""
    data_dir = run_root / "data/llm"
    w0_dir = data_dir / "checkpoints/W0"
    bench_by_cap = {int(r["max_tokens_cap"]): r for r in bench_summary["lengths"]}
    full_row = bench_by_cap[args.full_max_tokens]
    part_row = bench_by_cap[args.partial_max_tokens]

    n_prompts_full = int(full_row["calibrated_n_prompts"])
    n_prompts_part = int(part_row["calibrated_n_prompts"])
    step_timings_cal = {
        "full": float(full_row["t_total_step_s"]),
        "partial": float(part_row["t_total_step_s"]),
    }

    campaign_state_path = data_dir / "campaign_state.json"
    campaign_state = (
        json.loads(campaign_state_path.read_text())
        if campaign_state_path.is_file() and not args.force
        else {"completed_runs": []}
    )
    completed = set(campaign_state["completed_runs"])

    device = torch.device("cuda:0")
    tokenizer = _load_canonical_tokenizer(args.teacher_model)
    all_needed = list(splits.opd_pool) + list(splits.eval_500)
    prompt_cache = build_prompt_id_cache(tokenizer, all_needed)

    sampler = VLLMStudentSampler(
        str(w0_dir),
        args.teacher_model,
        seed=args.seed,
        gpu_memory_utilization=args.vllm_mem_util,
        max_model_len=args.full_max_tokens + 2048,
    )
    sampler.sleep(level=1)
    teacher = _load_hf_model(
        args.teacher_model,
        is_trainable=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )
    student = _load_hf_model(
        str(w0_dir),
        is_trainable=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )

    sw = args.switch_step
    tot = args.total_steps
    switch_len = tot - sw
    campaign_total = tot + tot + switch_len + switch_len

    plan = [
        {
            "run_name": "R1_full",
            "mode": "full",
            "cap": args.full_max_tokens,
            "n_prompts": n_prompts_full,
            "start": 0,
            "end": tot,
            "ckpt": w0_dir,
            "load_opt": False,
            "base": 0,
        },
        {
            "run_name": "R2_partial",
            "mode": "partial",
            "cap": args.partial_max_tokens,
            "n_prompts": n_prompts_part,
            "start": 0,
            "end": tot,
            "ckpt": w0_dir,
            "load_opt": False,
            "base": tot,
        },
        {
            "run_name": "R3_partial_to_full",
            "mode": "full",
            "cap": args.full_max_tokens,
            "n_prompts": n_prompts_full,
            "start": sw,
            "end": tot,
            "ckpt": data_dir / f"checkpoints/R2_partial/step_{sw}",
            "load_opt": True,
            "base": 2 * tot,
        },
        {
            "run_name": "R4_full_to_partial",
            "mode": "partial",
            "cap": args.partial_max_tokens,
            "n_prompts": n_prompts_part,
            "start": sw,
            "end": tot,
            "ckpt": data_dir / f"checkpoints/R1_full/step_{sw}",
            "load_opt": True,
            "base": 2 * tot + switch_len,
        },
    ]

    eval_time_cal_s = 60.0
    for idx, spec in enumerate(plan):
        rname = str(spec["run_name"])
        if rname in completed:
            continue
        rem_specs = [s for s in plan[idx + 1 :] if str(s["run_name"]) not in completed]
        eval_time_cal_s = _execute_opd_arm(
            run_name=rname,
            mode=str(spec["mode"]),
            max_tokens_cap=int(spec["cap"]),
            n_prompts=int(spec["n_prompts"]),
            start_step=int(spec["start"]),
            end_step=int(spec["end"]),
            init_ckpt_dir=Path(spec["ckpt"]),
            load_optimizer_state=bool(spec["load_opt"]),
            args=args,
            run_root=run_root,
            splits=splits,
            prompt_cache=prompt_cache,
            tokenizer=tokenizer,
            teacher=teacher,
            student=student,
            sampler=sampler,
            step_timings_cal=step_timings_cal,
            campaign_done_base=int(spec["base"]),
            campaign_total_steps=campaign_total,
            eval_time_cal_s=eval_time_cal_s,
            remaining_plan_specs=rem_specs,
        )
        completed.add(rname)
        campaign_state["completed_runs"] = sorted(completed)
        _atomic_write_text(
            campaign_state_path, json.dumps(campaign_state, indent=2) + "\n"
        )

    sampler.close()
    del student, teacher
    gc.collect()
    torch.cuda.empty_cache()


def stage_plot(args: argparse.Namespace, run_root: Path) -> List[Path]:
    """Render all learning curve, runtime, and diagnostic plots."""
    update_status(
        run_root,
        run_id=args.run_id,
        stage="plot",
        detail="Rendering learning curves, runtime breakdown, and diagnostic figures",
    )
    paths = render_all_plots(run_root)
    print("PLOTS WRITTEN:", [str(p) for p in paths])
    camp_path = run_root / "data/llm/campaign_state.json"
    if camp_path.is_file():
        camp = json.loads(camp_path.read_text())
        expected = {"R1_full", "R2_partial", "R3_partial_to_full", "R4_full_to_partial"}
        if expected.issubset(set(camp.get("completed_runs", []))):
            camp_total = 2 * args.total_steps + 2 * (
                args.total_steps - args.switch_step
            )
            update_status(
                run_root,
                run_id=args.run_id,
                stage="DONE",
                detail="All 4 OPD runs, runtime benchmark, and plots completed",
                run_step=1,
                run_total_steps=1,
                campaign_done_steps=camp_total,
                campaign_total_steps=camp_total,
                run_eta_s=0.0,
                campaign_eta_s=0.0,
            )
    return paths


def write_manifest(
    args: argparse.Namespace,
    run_root: Path,
    ws_summary: Optional[Dict[str, Any]] = None,
    bench_summary: Optional[Dict[str, Any]] = None,
) -> None:
    """Write or merge run manifest without dropping completed stage summaries."""
    manifest_path = run_root / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    ws_path = run_root / "data/llm/warmstart_summary.json"
    bench_path = run_root / "data/llm/step0_runtime_benchmark.json"
    if ws_summary is None:
        if ws_path.is_file():
            ws_summary = json.loads(ws_path.read_text())
        else:
            ws_summary = existing.get("warmstart") or {}
    if bench_summary is None:
        if bench_path.is_file():
            bench_summary = json.loads(bench_path.read_text())
        else:
            bench_summary = existing.get("benchmark") or {}

    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-test"
    )
    payload = {
        "run_id": args.run_id,
        "teacher_model": args.teacher_model,
        "student_model": args.student_model,
        "loss_mode": args.loss_mode,
        "full_max_tokens": args.full_max_tokens,
        "partial_max_tokens": args.partial_max_tokens,
        "total_steps": args.total_steps,
        "switch_step": args.switch_step,
        "eval_every": args.eval_every,
        "eval_samples": args.eval_samples,
        "kl_probe_size": 128,
        "target_tokens_per_step": args.target_tokens_per_step,
        "n_samples_per_prompt": args.n_samples_per_prompt,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "seed": args.seed,
        "student_master_dtype": "float32",
        "autocast_dtype": "bfloat16",
        "sampling_train_temp": 1.0,
        "sampling_train_top_p": 1.0,
        "sampling_eval_temp": 0.6,
        "sampling_eval_top_p": 0.95,
        "gpu_name": gpu_name,
        "warmstart": ws_summary,
        "benchmark": bench_summary,
    }
    _atomic_write_text(manifest_path, json.dumps(payload, indent=2) + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "check",
            "warmstart",
            "warmstart_gen",
            "warmstart_sft",
            "warmstart_eval",
            "benchmark",
            "train",
            "plot",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--run-id", default="llm-opd-switching-v1")
    parser.add_argument("--runs-dir", type=Path, default=Path("experiments/runs"))
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER)
    parser.add_argument("--student-model", default=DEFAULT_STUDENT)
    parser.add_argument(
        "--loss-mode", choices=["sampled_rkl", "full_rkl"], default="sampled_rkl"
    )
    parser.add_argument("--full-max-tokens", type=int, default=2048)
    parser.add_argument("--partial-max-tokens", type=int, default=512)
    parser.add_argument("--total-steps", type=int, default=250)
    parser.add_argument("--switch-step", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-samples", type=int, default=4)
    parser.add_argument("--target-tokens-per-step", type=int, default=32768)
    parser.add_argument("--n-samples-per-prompt", type=int, default=4)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--warmstart-target", type=int, default=2000)
    parser.add_argument("--warmstart-lr", type=float, default=1e-5)
    parser.add_argument("--vllm-mem-util", type=float, default=0.28)
    parser.add_argument("--benchmark-warmup-steps", type=int, default=2)
    parser.add_argument("--benchmark-timed-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_root = args.runs_dir / args.run_id
    run_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "check":
        stage_check(args, run_root)
        return
    if args.stage == "plot":
        write_manifest(args, run_root)
        stage_plot(args, run_root)
        return

    write_manifest(args, run_root)
    splits = load_and_split_math(seed=args.seed)
    ws_summary: Optional[Dict[str, Any]] = None
    bench_summary: Optional[Dict[str, Any]] = None

    if args.stage == "warmstart_gen":
        stage_warmstart_gen(args, run_root, splits)
        return
    if args.stage == "warmstart_sft":
        stage_warmstart_sft(args, run_root, splits)
        return
    if args.stage == "warmstart_eval":
        ws_summary = stage_warmstart_eval(args, run_root, splits)
        write_manifest(args, run_root, ws_summary=ws_summary)
        return
    if args.stage in {"warmstart", "all"}:
        ws_summary = stage_warmstart(args, run_root, splits)
        write_manifest(args, run_root, ws_summary=ws_summary)
    if args.stage in {"benchmark", "all"}:
        bench_summary = stage_benchmark(args, run_root, splits)
        write_manifest(
            args, run_root, ws_summary=ws_summary, bench_summary=bench_summary
        )
    if args.stage in {"train", "all"}:
        if bench_summary is None:
            bench_path = run_root / "data/llm/step0_runtime_benchmark.json"
            if not bench_path.is_file():
                raise RuntimeError(
                    "step0_runtime_benchmark.json missing; run benchmark first"
                )
            bench_summary = json.loads(bench_path.read_text())
        if ws_summary is None:
            ws_path = run_root / "data/llm/warmstart_summary.json"
            if ws_path.is_file():
                ws_summary = json.loads(ws_path.read_text())
        write_manifest(
            args, run_root, ws_summary=ws_summary, bench_summary=bench_summary
        )
        stage_train(args, run_root, splits, bench_summary)
    if args.stage == "all":
        stage_plot(args, run_root)


if __name__ == "__main__":
    main()
