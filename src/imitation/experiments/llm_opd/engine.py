"""Colocated vLLM sampler, teacher logprob scorer, OPD loss, and trainer."""

import contextlib
import gc
import os
import random
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class RolloutBatch:
    """On-policy student rollouts generated from canonical prompt token IDs."""

    prompt_ids: List[List[int]]
    response_ids: List[List[int]]
    vllm_logprobs: List[List[float]]
    finish_reasons: List[str]
    prompt_indices: List[int]
    t_rollout_s: float

    @property
    def n_rollouts(self) -> int:
        return len(self.response_ids)

    @property
    def n_supervised_tokens(self) -> int:
        return sum(len(r) for r in self.response_ids)


@dataclass
class StepMetrics:
    """Timing, throughput, length, and optimization telemetry for one OPD step."""

    run_name: str
    mode: str
    step: int
    max_tokens_cap: int
    n_prompts: int
    n_rollouts: int
    n_supervised_tokens: int
    cum_supervised_tokens: int
    t_rollout_s: float
    t_teacher_s: float
    t_train_s: float
    t_sync_s: float
    t_total_step_s: float
    cum_train_wall_s: float
    effective_tok_per_s: float
    rollout_tok_per_s: float
    mean_len: float
    p50_len: float
    p95_len: float
    max_len: int
    trunc_rate: float
    mean_rkl: float
    pg_loss: float
    logprob_sync_mae: float
    grad_norm: float
    lr: float
    peak_vram_gb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def cuda_sync_time() -> float:
    """Return synchronized wall-clock timestamp."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _bf16_autocast(device: torch.device) -> Any:
    """Use BF16 autocast on CUDA while keeping CPU unit tests in FP32."""
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def compute_response_logprobs_from_logits(
    logits: torch.Tensor,
    prompt_lens: Sequence[int],
    response_ids_list: Sequence[Sequence[int]],
) -> List[torch.Tensor]:
    """Extract per-token log-probabilities for each response from [B, T, V] logits."""
    logprobs_out: List[torch.Tensor] = []
    for idx, (p_len, resp_ids) in enumerate(zip(prompt_lens, response_ids_list)):
        r_len = len(resp_ids)
        if r_len == 0:
            logprobs_out.append(
                torch.empty(0, dtype=torch.float32, device=logits.device)
            )
            continue
        if p_len < 1:
            raise ValueError(f"prompt_len must be >= 1, got {p_len}")
        pos_logits = logits[idx, p_len - 1 : p_len + r_len - 1, :].float()
        targets = torch.as_tensor(resp_ids, dtype=torch.long, device=logits.device)
        tok_lp = -F.cross_entropy(pos_logits, targets, reduction="none")
        logprobs_out.append(tok_lp)
    return logprobs_out


def compute_sampled_rkl_token_losses(
    cur_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    kl_clip: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Thinking Machines sampled-token reverse-KL surrogate loss sum.

    Returns:
        Tuple of (pg_loss_sum, rkl_sum) where rkl_sum = sum(student - teacher).
    """
    if cur_logprobs.numel() == 0:
        zero = cur_logprobs.sum()
        return zero, zero.detach()
    student_old_lp = cur_logprobs.detach()
    rkl = student_old_lp - teacher_logprobs.detach()
    advantage = (-rkl).clamp(-kl_clip, kl_clip).detach()
    pg_loss_sum = -(advantage * cur_logprobs).sum()
    return pg_loss_sum, rkl.sum().detach()


def compute_full_vocab_rkl_sum(
    student_pos_logits: torch.Tensor,
    teacher_pos_logits: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute exact analytic sum_t KL(p_student || p_teacher) in memory-safe chunks."""
    n_tok = student_pos_logits.shape[0]
    if n_tok == 0:
        return student_pos_logits.sum()
    total_kl = student_pos_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        s_lp = F.log_softmax(student_pos_logits[start:end].float(), dim=-1)
        with torch.no_grad():
            t_lp = F.log_softmax(teacher_pos_logits[start:end].float(), dim=-1)
        s_p = s_lp.exp()
        total_kl = total_kl + (s_p * (s_lp - t_lp)).sum()
    return total_kl


def _build_right_padded_batch(
    prompt_ids_list: Sequence[Sequence[int]],
    response_ids_list: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Build right-padded input_ids and attention_mask for prompt+response pairs."""
    seqs = [list(p) + list(r) for p, r in zip(prompt_ids_list, response_ids_list)]
    max_len = max(len(s) for s in seqs)
    batch_size = len(seqs)
    input_ids = torch.full(
        (batch_size, max_len), pad_token_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for idx, seq in enumerate(seqs):
        n = len(seq)
        input_ids[idx, :n] = torch.as_tensor(seq, dtype=torch.long, device=device)
        attention_mask[idx, :n] = 1
    prompt_lens = [len(p) for p in prompt_ids_list]
    return input_ids, attention_mask, prompt_lens


def _iter_length_sorted_microbatches(
    n_items: int,
    lengths: Sequence[int],
    micro_batch_size: int,
) -> List[List[int]]:
    """Group sequence indices sorted by length to minimize padding overhead."""
    order = sorted(range(n_items), key=lambda i: lengths[i], reverse=True)
    return [
        order[start : start + micro_batch_size]
        for start in range(0, n_items, micro_batch_size)
    ]


def score_teacher_logprobs(
    teacher_model: Any,
    rollouts: RolloutBatch,
    pad_token_id: int,
    device: torch.device,
    micro_batch_size: int = 4,
) -> Tuple[List[torch.Tensor], float]:
    """Run one causal teacher forward pass per rollout to obtain response logprobs."""
    t0 = cuda_sync_time()
    n_items = rollouts.n_rollouts
    if n_items == 0:
        return [], 0.0
    total_lens = [
        len(p) + len(r) for p, r in zip(rollouts.prompt_ids, rollouts.response_ids)
    ]
    results: List[Optional[torch.Tensor]] = [None] * n_items
    teacher_model.eval()
    with torch.no_grad(), _bf16_autocast(device):
        for batch_indices in _iter_length_sorted_microbatches(
            n_items, total_lens, micro_batch_size
        ):
            p_sub = [rollouts.prompt_ids[i] for i in batch_indices]
            r_sub = [rollouts.response_ids[i] for i in batch_indices]
            input_ids, attention_mask, p_lens = _build_right_padded_batch(
                p_sub, r_sub, pad_token_id, device
            )
            outputs = teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            lps = compute_response_logprobs_from_logits(outputs.logits, p_lens, r_sub)
            for idx, lp in zip(batch_indices, lps):
                results[idx] = lp.detach()
    t_teacher = cuda_sync_time() - t0
    return [r for r in results if r is not None], t_teacher


def _extract_sampled_logprobs(output: Any) -> List[float]:
    """Extract chosen-token logprobs from a vLLM CompletionOutput object."""
    lps = getattr(output, "logprobs", None)
    toks = output.token_ids
    if not lps:
        return [0.0] * len(toks)
    extracted: List[float] = []
    for tok_id, lp_entry in zip(toks, lps):
        if lp_entry is None:
            extracted.append(0.0)
            continue
        if isinstance(lp_entry, dict):
            tok_int = int(tok_id)
            if tok_int not in lp_entry:
                raise RuntimeError(
                    f"Sampled token id {tok_int} missing from vLLM logprobs dict"
                )
            val = lp_entry[tok_int]
            if hasattr(val, "logprob"):
                extracted.append(float(val.logprob))
            elif val is not None:
                extracted.append(float(val))
            else:
                raise RuntimeError(f"Logprob value None for sampled token {tok_int}")
        else:
            extracted.append(float(getattr(lp_entry, "logprob", lp_entry)))
    return extracted


class VLLMStudentSampler:
    """Colocated vLLM sampler with sleep/wake memory sharing and fast weight sync."""

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        seed: int = 0,
        gpu_memory_utilization: float = 0.28,
        max_model_len: int = 4096,
    ) -> None:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM  # type: ignore

        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.seed = seed
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self._sleeping = False

        kwargs: Dict[str, Any] = {
            "model": model_path,
            "tokenizer": tokenizer_path,
            "dtype": "bfloat16",
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "enable_sleep_mode": True,
            "enable_prefix_caching": True,
            "seed": seed,
            "trust_remote_code": False,
        }
        try:
            self.llm = LLM(**kwargs)
        except TypeError:
            kwargs.pop("enable_sleep_mode", None)
            self.llm = LLM(**kwargs)

    def wake_up(self) -> None:
        """Wake vLLM engine if sleeping."""
        if self._sleeping and hasattr(self.llm, "wake_up"):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.llm.wake_up()
            self._sleeping = False

    def sleep(self, level: int = 1) -> None:
        """Put vLLM engine to sleep to reclaim KV cache & weight VRAM."""
        if not self._sleeping and hasattr(self.llm, "sleep"):
            try:
                self.llm.sleep(level=level)
                self._sleeping = True
            except Exception:
                self._sleeping = False

    def close(self) -> None:
        """Sleep, destroy vLLM engine, clean distributed state, and free VRAM."""
        if hasattr(self, "llm") and self.llm is not None:
            try:
                self.sleep(level=1)
            except Exception:
                pass
            del self.llm
            self.llm = None
        try:
            from vllm.distributed.parallel_state import (  # type: ignore
                cleanup_dist_env_and_memory,
            )

            cleanup_dist_env_and_memory()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def sync_weights(self, student_model: Any) -> float:
        """Sync HF student weights into colocated vLLM and reset prefix cache."""
        t0 = cuda_sync_time()
        self.wake_up()
        if not hasattr(self.llm, "apply_model"):
            raise RuntimeError(
                "VLLM engine does not expose apply_model for in-process sync"
            )
        state_items = [
            (name, param.detach().to(dtype=torch.bfloat16))
            for name, param in student_model.named_parameters()
        ]
        self.llm.apply_model(lambda m: m.load_weights(state_items))
        state_items.clear()
        if hasattr(self.llm, "reset_prefix_cache"):
            self.llm.reset_prefix_cache()
        return cuda_sync_time() - t0

    def generate(
        self,
        prompt_ids_list: Sequence[List[int]],
        n_samples: int,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop_token_ids: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
        sleep_after: bool = True,
    ) -> RolloutBatch:
        """Sample student rollouts using canonical prompt_token_ids."""
        from vllm import SamplingParams, TokensPrompt  # type: ignore

        self.wake_up()
        prompts = [TokensPrompt(prompt_token_ids=list(p)) for p in prompt_ids_list]
        params = SamplingParams(
            n=n_samples,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            logprobs=1,
            stop_token_ids=list(stop_token_ids) if stop_token_ids else None,
            include_stop_str_in_output=True,
            seed=seed,
        )
        t0 = cuda_sync_time()
        request_outputs = self.llm.generate(prompts, params, use_tqdm=False)
        t_rollout = cuda_sync_time() - t0

        out_prompt_ids: List[List[int]] = []
        out_resp_ids: List[List[int]] = []
        out_vllm_lps: List[List[float]] = []
        out_finish: List[str] = []
        out_prompt_idx: List[int] = []

        for p_idx, req_out in enumerate(request_outputs):
            p_ids = list(prompt_ids_list[p_idx])
            for comp in req_out.outputs:
                tok_ids = [int(t) for t in comp.token_ids]
                if not tok_ids:
                    continue
                lps = _extract_sampled_logprobs(comp)
                finish = str(getattr(comp, "finish_reason", "length") or "length")
                out_prompt_ids.append(p_ids)
                out_resp_ids.append(tok_ids)
                out_vllm_lps.append(lps)
                out_finish.append(finish)
                out_prompt_idx.append(p_idx)

        if sleep_after:
            self.sleep(level=1)

        return RolloutBatch(
            prompt_ids=out_prompt_ids,
            response_ids=out_resp_ids,
            vllm_logprobs=out_vllm_lps,
            finish_reasons=out_finish,
            prompt_indices=out_prompt_idx,
            t_rollout_s=t_rollout,
        )


def opd_train_step(
    student_model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    rollouts: RolloutBatch,
    teacher_logprobs: Optional[Sequence[torch.Tensor]],
    teacher_model: Optional[Any],
    pad_token_id: int,
    device: torch.device,
    run_name: str,
    mode: str,
    step: int,
    max_tokens_cap: int,
    n_prompts: int,
    cum_supervised_tokens: int,
    cum_train_wall_s: float,
    t_sync_s: float,
    t_teacher_s: float,
    loss_mode: str = "sampled_rkl",
    kl_clip: float = 20.0,
    max_grad_norm: float = 1.0,
    micro_batch_size: int = 4,
) -> StepMetrics:
    """Run one token-mean OPD optimizer step over all student rollout tokens."""
    t0 = cuda_sync_time()
    n_items = rollouts.n_rollouts
    total_tokens = rollouts.n_supervised_tokens
    if n_items == 0 or total_tokens == 0:
        raise ValueError("Cannot execute OPD step on empty rollout batch")
    if loss_mode == "sampled_rkl" and teacher_logprobs is None:
        raise ValueError("teacher_logprobs is required for loss_mode='sampled_rkl'")
    if loss_mode == "full_rkl" and teacher_model is None:
        raise ValueError("teacher_model is required for loss_mode='full_rkl'")

    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    student_model.train()
    optimizer.zero_grad(set_to_none=True)
    total_lens = [
        len(p) + len(r) for p, r in zip(rollouts.prompt_ids, rollouts.response_ids)
    ]

    total_pg_loss = 0.0
    total_rkl = 0.0
    total_sync_abs_err = 0.0

    for batch_indices in _iter_length_sorted_microbatches(
        n_items, total_lens, micro_batch_size
    ):
        p_sub = [rollouts.prompt_ids[i] for i in batch_indices]
        r_sub = [rollouts.response_ids[i] for i in batch_indices]
        input_ids, attention_mask, p_lens = _build_right_padded_batch(
            p_sub, r_sub, pad_token_id, device
        )
        with _bf16_autocast(device):
            student_outputs = student_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )

        if loss_mode == "full_rkl":
            assert teacher_model is not None
            teacher_model.eval()
            with torch.no_grad(), _bf16_autocast(device):
                teacher_outputs = teacher_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            mb_loss_sum = student_outputs.logits.new_zeros((), dtype=torch.float32)
            for local_i, (p_len, r_ids) in enumerate(zip(p_lens, r_sub)):
                r_len = len(r_ids)
                if r_len == 0:
                    continue
                s_slice = student_outputs.logits[
                    local_i, p_len - 1 : p_len + r_len - 1, :
                ]
                t_slice = teacher_outputs.logits[
                    local_i, p_len - 1 : p_len + r_len - 1, :
                ]
                mb_loss_sum = mb_loss_sum + compute_full_vocab_rkl_sum(s_slice, t_slice)
            s_lps = compute_response_logprobs_from_logits(
                student_outputs.logits.detach(), p_lens, r_sub
            )
            t_lps_mb = (
                [teacher_logprobs[idx] for idx in batch_indices]
                if teacher_logprobs is not None
                else compute_response_logprobs_from_logits(
                    teacher_outputs.logits.detach(), p_lens, r_sub
                )
            )
            for idx, s_lp, t_lp in zip(batch_indices, s_lps, t_lps_mb):
                v_lp = torch.as_tensor(
                    rollouts.vllm_logprobs[idx], dtype=torch.float32, device=device
                )
                total_rkl += float((s_lp.detach() - t_lp.detach()).sum().item())
                total_sync_abs_err += float((v_lp - s_lp.detach()).abs().sum().item())
            total_pg_loss += float(mb_loss_sum.detach().item())
        else:
            assert teacher_logprobs is not None
            s_lps = compute_response_logprobs_from_logits(
                student_outputs.logits, p_lens, r_sub
            )
            mb_loss_sum = student_outputs.logits.new_zeros((), dtype=torch.float32)
            for idx, s_lp in zip(batch_indices, s_lps):
                t_lp = teacher_logprobs[idx]
                pg_sum, rkl_sum = compute_sampled_rkl_token_losses(
                    s_lp, t_lp, kl_clip=kl_clip
                )
                mb_loss_sum = mb_loss_sum + pg_sum
                v_lp = torch.as_tensor(
                    rollouts.vllm_logprobs[idx], dtype=torch.float32, device=device
                )
                total_pg_loss += float(pg_sum.detach().item())
                total_rkl += float(rkl_sum.item())
                total_sync_abs_err += float((v_lp - s_lp.detach()).abs().sum().item())

        scaled_loss = mb_loss_sum / float(total_tokens)
        scaled_loss.backward()

    grad_norm_t = torch.nn.utils.clip_grad_norm_(
        student_model.parameters(), max_grad_norm
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if scheduler is not None:
        scheduler.step()
    t_train_s = cuda_sync_time() - t0

    lens = np.asarray([len(r) for r in rollouts.response_ids], dtype=np.float64)
    trunc_rate = float(
        sum(1 for f in rollouts.finish_reasons if f == "length") / max(1, n_items)
    )
    t_total = rollouts.t_rollout_s + t_teacher_s + t_train_s + t_sync_s
    new_cum_tokens = cum_supervised_tokens + total_tokens
    new_cum_wall = cum_train_wall_s + t_total
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**3))
        if torch.cuda.is_available() and device.type == "cuda"
        else 0.0
    )
    cur_lr = float(optimizer.param_groups[0]["lr"])

    return StepMetrics(
        run_name=run_name,
        mode=mode,
        step=step,
        max_tokens_cap=max_tokens_cap,
        n_prompts=n_prompts,
        n_rollouts=n_items,
        n_supervised_tokens=total_tokens,
        cum_supervised_tokens=new_cum_tokens,
        t_rollout_s=rollouts.t_rollout_s,
        t_teacher_s=t_teacher_s,
        t_train_s=t_train_s,
        t_sync_s=t_sync_s,
        t_total_step_s=t_total,
        cum_train_wall_s=new_cum_wall,
        effective_tok_per_s=float(total_tokens / max(1e-6, t_total)),
        rollout_tok_per_s=float(total_tokens / max(1e-6, rollouts.t_rollout_s)),
        mean_len=float(np.mean(lens)),
        p50_len=float(np.percentile(lens, 50)),
        p95_len=float(np.percentile(lens, 95)),
        max_len=int(np.max(lens)),
        trunc_rate=trunc_rate,
        mean_rkl=float(total_rkl / total_tokens),
        pg_loss=float(total_pg_loss / total_tokens),
        logprob_sync_mae=float(total_sync_abs_err / total_tokens),
        grad_norm=float(
            grad_norm_t.item() if isinstance(grad_norm_t, torch.Tensor) else grad_norm_t
        ),
        lr=cur_lr,
        peak_vram_gb=peak_vram_gb,
    )


def save_full_checkpoint(
    ckpt_dir: Path,
    student_model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    state: Dict[str, Any],
) -> None:
    """Atomically save HF weights, tokenizer, and optimizer/RNG state."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(
        tempfile.mkdtemp(prefix=f".{ckpt_dir.name}-", dir=str(ckpt_dir.parent))
    )
    try:
        student_model.save_pretrained(str(tmp_dir))
        if tokenizer is not None:
            tokenizer.save_pretrained(str(tmp_dir))
        rng_payload: Dict[str, Any] = {
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_cpu_rng": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_payload["torch_cuda_rng"] = torch.cuda.get_rng_state_all()
        trainer_payload = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "state": dict(state),
            "rng": rng_payload,
        }
        torch.save(trainer_payload, tmp_dir / "trainer_state.pt")
        backup_dir: Optional[Path] = None
        if ckpt_dir.exists():
            backup_dir = ckpt_dir.parent / f".backup-{ckpt_dir.name}-{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.rename(str(ckpt_dir), str(backup_dir))
        os.rename(str(tmp_dir), str(ckpt_dir))
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except BaseException:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def load_full_checkpoint_state(
    ckpt_dir: Path,
    student_model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Restore model weights, optimizer buffers, scheduler, and RNG states."""
    from transformers import AutoModelForCausalLM  # type: ignore

    ckpt_dir = Path(ckpt_dir)
    loaded = AutoModelForCausalLM.from_pretrained(
        str(ckpt_dir),
        torch_dtype=torch.float32,
    )
    student_model.load_state_dict(loaded.state_dict())
    del loaded
    payload = torch.load(
        ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False
    )
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    rng = payload.get("rng", {})
    if "python_rng" in rng:
        random.setstate(rng["python_rng"])
    if "numpy_rng" in rng:
        np.random.set_state(rng["numpy_rng"])
    if "torch_cpu_rng" in rng:
        torch.set_rng_state(rng["torch_cpu_rng"].cpu())
    if torch.cuda.is_available() and "torch_cuda_rng" in rng:
        torch.cuda.set_rng_state_all([t.cpu() for t in rng["torch_cuda_rng"]])
    return dict(payload["state"])
