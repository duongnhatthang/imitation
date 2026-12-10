"""Unit tests for LLM OPD switching, loss masking, deduplication, and plots."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from imitation.experiments.llm_opd.data import (
    MathExample,
    _fallback_normalize_answer,
    deduplicate_train_against_eval,
    extract_boxed_answer,
    verify_math_answer,
)
from imitation.experiments.llm_opd.engine import (
    RolloutBatch,
    _extract_sampled_logprobs,
    compute_full_vocab_rkl_sum,
    compute_response_logprobs_from_logits,
    compute_sampled_rkl_token_losses,
    opd_train_step,
    save_full_checkpoint,
    score_teacher_logprobs,
)
from imitation.experiments.llm_opd.plots import render_all_plots
from imitation.experiments.llm_opd.runner import (
    _build_lr_scheduler,
    _count_eval_steps,
    format_duration,
    update_status,
)

ROOT = Path(__file__).resolve().parents[2]


class _TinyCausalLM(nn.Module):
    """Minimal causal LM with HF-like logits output and save_pretrained stub."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        x = self.embed(input_ids)
        logits = self.proj(x)
        return type("Out", (), {"logits": logits})()

    def save_pretrained(self, save_dir: str) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "tiny_weights.pt")


def test_extract_boxed_and_verify_nested_braces():
    text = r"First $\boxed{wrong}$. Final answer: \boxed{\frac{1}{2}}."
    assert extract_boxed_answer(text) == r"\frac{1}{2}"
    assert verify_math_answer(text, r"\dfrac{1}{2}") == (True, True)
    assert verify_math_answer("No box 0.5", "0.5") == (False, False)


def test_deduplicate_train_against_eval_removes_exact_and_ngram():
    eval_items = [
        MathExample(
            problem_id="e1",
            problem=(
                "Find the sum of all positive integers n " "such that n^2 + 1 is prime."
            ),
            answer="3",
            subject="nt",
            level="3",
        )
    ]
    train_items = [
        MathExample(
            problem_id="t_exact",
            problem=(
                "Find the sum of all positive integers n "
                "such that  n^2 + 1 is prime."
            ),
            answer="3",
            subject="nt",
            level="3",
        ),
        MathExample(
            problem_id="t_near",
            problem=(
                "Find the sum of all positive integers n "
                "such that n^2 + 1 is prime! (variant)"
            ),
            answer="3",
            subject="nt",
            level="3",
        ),
        MathExample(
            problem_id="t_clean",
            problem="Compute 17 * 23 + 4.",
            answer="395",
            subject="alg",
            level="1",
        ),
    ]
    kept, removed = deduplicate_train_against_eval(train_items, eval_items, ngram_n=13)
    assert removed == 2
    assert [k.problem_id for k in kept] == ["t_clean"]


def test_response_logprobs_and_sampled_rkl_gradient_direction():
    logits = torch.randn(2, 6, 10, requires_grad=True)
    prompt_lens = [2, 3]
    responses = [[4, 5, 6], [7, 8]]
    lps = compute_response_logprobs_from_logits(logits, prompt_lens, responses)
    assert len(lps[0]) == 3
    assert len(lps[1]) == 2
    # Check exact match with manual log_softmax at shifted index
    manual_0 = torch.log_softmax(logits[0, 1:4, :].float(), dim=-1)
    assert torch.allclose(lps[0][0], manual_0[0, 4], atol=1e-5)
    manual_1 = torch.log_softmax(logits[1, 2:4, :].float(), dim=-1)
    assert torch.allclose(lps[1][1], manual_1[1, 8], atol=1e-5)

    # Zero gradient when teacher_logprobs == student_logprobs
    s_lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    t_lp = torch.tensor([-1.0, -2.0])
    pg_zero, rkl_zero = compute_sampled_rkl_token_losses(s_lp, t_lp)
    pg_zero.backward()
    assert torch.allclose(s_lp.grad, torch.zeros_like(s_lp))
    assert float(rkl_zero.item()) == pytest.approx(0.0)

    # Teacher prefers token 0 (-0.2 > -1.5) -> gradient pushes logp up (grad < 0)
    # Teacher dislikes token 1 (-3.0 < -0.5) -> gradient pushes logp down (grad > 0)
    s_lp2 = torch.tensor([-1.5, -0.5], requires_grad=True)
    t_lp2 = torch.tensor([-0.2, -3.0])
    pg_loss, _ = compute_sampled_rkl_token_losses(s_lp2, t_lp2)
    pg_loss.backward()
    assert s_lp2.grad[0] < 0
    assert s_lp2.grad[1] > 0


def test_full_vocab_rkl_matches_exact_kl():
    s_logits = torch.randn(10, 32, requires_grad=True)
    t_logits = torch.randn(10, 32)
    chunked = compute_full_vocab_rkl_sum(s_logits, t_logits, chunk_size=3)
    s_lp = torch.log_softmax(s_logits, dim=-1)
    t_lp = torch.log_softmax(t_logits, dim=-1)
    exact = (s_lp.exp() * (s_lp - t_lp)).sum()
    assert torch.allclose(chunked, exact, atol=1e-4)


def test_microbatch_token_mean_and_truncation_keeps_all_tokens():
    torch.manual_seed(0)
    student_mb = _TinyCausalLM(vocab_size=24, hidden_size=12)
    student_full = _TinyCausalLM(vocab_size=24, hidden_size=12)
    student_full.load_state_dict(student_mb.state_dict())

    teacher = _TinyCausalLM(vocab_size=24, hidden_size=12)
    rollouts = RolloutBatch(
        prompt_ids=[[1, 2], [3, 4, 5], [6, 7]],
        response_ids=[[8, 9, 10, 11], [12, 13], [14, 15, 16]],
        vllm_logprobs=[[-3.0] * 4, [-3.0] * 2, [-3.0] * 3],
        finish_reasons=["length", "stop", "length"],
        prompt_indices=[0, 1, 2],
        t_rollout_s=0.5,
    )
    assert rollouts.n_supervised_tokens == 9  # No fake EOS added on "length"

    device = torch.device("cpu")
    t_lps, _ = score_teacher_logprobs(
        teacher, rollouts, pad_token_id=0, device=device, micro_batch_size=2
    )
    assert [len(t) for t in t_lps] == [4, 2, 3]

    opt_mb = torch.optim.SGD(student_mb.parameters(), lr=0.1)
    opt_full = torch.optim.SGD(student_full.parameters(), lr=0.1)
    m_mb = opd_train_step(
        student_model=student_mb,
        optimizer=opt_mb,
        scheduler=None,
        rollouts=rollouts,
        teacher_logprobs=t_lps,
        teacher_model=None,
        pad_token_id=0,
        device=device,
        run_name="r_mb",
        mode="partial",
        step=1,
        max_tokens_cap=4,
        n_prompts=3,
        cum_supervised_tokens=0,
        cum_train_wall_s=0.0,
        t_sync_s=0.1,
        t_teacher_s=0.2,
        micro_batch_size=1,
    )
    m_full = opd_train_step(
        student_model=student_full,
        optimizer=opt_full,
        scheduler=None,
        rollouts=rollouts,
        teacher_logprobs=t_lps,
        teacher_model=None,
        pad_token_id=0,
        device=device,
        run_name="r_full",
        mode="full",
        step=1,
        max_tokens_cap=4,
        n_prompts=3,
        cum_supervised_tokens=0,
        cum_train_wall_s=0.0,
        t_sync_s=0.1,
        t_teacher_s=0.2,
        micro_batch_size=3,
    )
    assert m_mb.pg_loss == pytest.approx(m_full.pg_loss, abs=1e-5)
    assert m_mb.trunc_rate == pytest.approx(2.0 / 3.0)
    for (_, p1), (_, p2) in zip(
        student_mb.named_parameters(), student_full.named_parameters()
    ):
        assert torch.allclose(p1, p2, atol=1e-5)


def test_lr_scheduler_constant_after_warmup_and_checkpoint_roundtrip(tmp_path):
    model = _TinyCausalLM(vocab_size=16, hidden_size=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    sched = _build_lr_scheduler(opt, warmup_steps=5)
    lrs = []
    for _ in range(12):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[:4] == sorted(lrs[:4])
    assert all(x == pytest.approx(1e-6) for x in lrs[5:])

    ckpt_dir = tmp_path / "ckpt_step_150"
    save_full_checkpoint(
        ckpt_dir,
        model,
        None,
        opt,
        sched,
        {
            "step": 150,
            "cum_supervised_tokens": 5000000,
            "cum_train_wall_s": 123.4,
            "prompt_cursor": 900,
        },
    )
    payload = torch.load(ckpt_dir / "trainer_state.pt", weights_only=False)
    assert payload["state"]["step"] == 150
    assert payload["state"]["cum_supervised_tokens"] == 5000000
    assert "optimizer" in payload and "scheduler" in payload


def test_status_eta_and_llm_plots_and_pdf_inclusion(tmp_path):
    assert format_duration(3661) == "01:01:01"
    assert format_duration(None) == "unknown"
    assert _count_eval_steps(0, 40, 20, 30) == [0, 20, 30, 40]
    assert _count_eval_steps(150, 250, 20, 150) == [150, 160, 180, 200, 220, 240, 250]

    run_root = tmp_path / "runs/test_run"
    update_status(
        run_root,
        run_id="test_run",
        stage="train:R1_full",
        detail="mode=full L=2048",
        run_step=10,
        run_total_steps=250,
        campaign_done_steps=10,
        campaign_total_steps=700,
        run_eta_s=1200,
        campaign_eta_s=4500,
        sec_per_step=5.0,
        effective_tok_s=6500.0,
        phase_times={"roll": 2.0, "teach": 1.0, "train": 1.8, "sync": 0.2},
        latest_eval={
            "run_name": "R1_full",
            "step": 0,
            "math500_acc": 0.48,
            "math500_se": 0.02,
            "finish_rate": 0.90,
            "early_kl": 0.12,
            "late_kl": 0.25,
        },
        sync_mae=0.004,
        peak_vram_gb=61.2,
    )
    txt = (run_root / "status.txt").read_text()
    assert "RUN_ETA: 00:20:00" in txt
    assert "CAMPAIGN_ETA: 01:15:00" in txt

    # Populate synthetic JSONL + summary files and verify plot & PDF output
    data_dir = run_root / "data/llm"
    data_dir.mkdir(parents=True)
    (run_root / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "test_run",
                "loss_mode": "sampled_rkl",
                "total_steps": 40,
                "switch_step": 20,
                "target_tokens_per_step": 32768,
                "gpu_name": "TestGPU",
            }
        )
    )
    (data_dir / "warmstart_summary.json").write_text(
        json.dumps({"teacher_math500_acc": 0.85, "w0_math500_acc": 0.48})
    )
    (data_dir / "step0_runtime_benchmark.json").write_text(
        json.dumps(
            {
                "lengths": [
                    {
                        "max_tokens_cap": 256,
                        "speedup_vs_full": 2.5,
                        "effective_tok_per_s": 12000,
                        "t_rollout_s": 1.0,
                        "t_teacher_s": 0.5,
                        "t_train_s": 1.0,
                        "t_sync_s": 0.1,
                        "p50_len": 256,
                        "mean_len": 230,
                        "p95_len": 256,
                        "trunc_rate": 0.75,
                    },
                    {
                        "max_tokens_cap": 512,
                        "speedup_vs_full": 1.8,
                        "effective_tok_per_s": 8600,
                        "t_rollout_s": 1.6,
                        "t_teacher_s": 0.6,
                        "t_train_s": 1.2,
                        "t_sync_s": 0.1,
                        "p50_len": 410,
                        "mean_len": 380,
                        "p95_len": 512,
                        "trunc_rate": 0.35,
                    },
                    {
                        "max_tokens_cap": 2048,
                        "speedup_vs_full": 1.0,
                        "effective_tok_per_s": 4800,
                        "t_rollout_s": 4.5,
                        "t_teacher_s": 0.8,
                        "t_train_s": 1.4,
                        "t_sync_s": 0.1,
                        "p50_len": 520,
                        "mean_len": 640,
                        "p95_len": 1600,
                        "trunc_rate": 0.04,
                    },
                ]
            }
        )
    )
    (data_dir / "eval_metrics.jsonl").write_text(
        json.dumps(
            {
                "run_name": "R1_full",
                "mode": "full",
                "step": 0,
                "cum_supervised_tokens": 0,
                "cum_train_wall_s": 0.0,
                "math500_acc": 0.48,
                "math500_se": 0.02,
                "finish_rate": 0.90,
                "early_kl": 0.12,
                "late_kl": 0.25,
            }
        )
        + "\n"
    )
    (data_dir / "step_metrics.jsonl").write_text(
        json.dumps(
            {
                "run_name": "R1_full",
                "mode": "full",
                "step": 1,
                "n_supervised_tokens": 32000,
                "t_rollout_s": 4.2,
                "t_teacher_s": 0.8,
                "t_train_s": 1.3,
                "t_sync_s": 0.1,
                "t_total_step_s": 6.4,
                "logprob_sync_mae": 0.004,
                "mean_rkl": 0.10,
                "effective_tok_per_s": 5100.0,
            }
        )
        + "\n"
    )
    written = render_all_plots(run_root)
    assert len(written) == 3
    for p in written:
        assert p.is_file() and p.stat().st_size > 0

    spec = importlib.util.spec_from_file_location(
        "compile_results_pdf", ROOT / "experiments/compile_results_pdf.py"
    )
    compiler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compiler)
    pages = compiler.figure_pages(run_root / "plots")
    assert [(sec, fam) for sec, fam, _ in pages] == [
        ("Learning curves", "llm"),
        ("Runtime", "llm"),
        ("Diagnostics", "llm"),
    ]


def test_fp32_master_weights_update_at_1e6_and_bf16_would_underflow():
    torch.manual_seed(0)
    fp32_w = torch.randn(4096, dtype=torch.float32) * 0.02
    bf16_w = fp32_w.to(torch.bfloat16)

    p_fp32 = nn.Parameter(fp32_w.clone())
    opt_fp32 = torch.optim.AdamW([p_fp32], lr=1e-6, weight_decay=0.0)
    p_fp32.grad = torch.ones_like(p_fp32) * 0.1
    opt_fp32.step()
    frac_fp32 = float((p_fp32.detach() != fp32_w).float().mean().item())
    assert frac_fp32 > 0.99

    p_bf16 = nn.Parameter(bf16_w.clone())
    opt_bf16 = torch.optim.AdamW([p_bf16], lr=1e-6, weight_decay=0.0)
    p_bf16.grad = torch.ones_like(p_bf16) * 0.1
    opt_bf16.step()
    frac_bf16 = float((p_bf16.detach() != bf16_w).float().mean().item())
    assert frac_bf16 < 0.05


def test_fallback_normalize_preserves_braces():
    assert _fallback_normalize_answer(r"\frac{1}{2}") == r"\frac{1}{2}"
    assert _fallback_normalize_answer(r"\text{yes}") == "yes"


def test_full_vocab_rkl_step_without_precomputed_teacher_logprobs():
    torch.manual_seed(1)
    student = _TinyCausalLM(vocab_size=16, hidden_size=8)
    teacher = _TinyCausalLM(vocab_size=16, hidden_size=8)
    opt = torch.optim.SGD(student.parameters(), lr=0.05)
    rollouts = RolloutBatch(
        prompt_ids=[[1, 2], [3, 4, 5]],
        response_ids=[[6, 7, 8], [9, 10]],
        vllm_logprobs=[[-2.5] * 3, [-2.5] * 2],
        finish_reasons=["stop", "length"],
        prompt_indices=[0, 1],
        t_rollout_s=0.1,
    )
    metrics = opd_train_step(
        student_model=student,
        optimizer=opt,
        scheduler=None,
        rollouts=rollouts,
        teacher_logprobs=None,
        teacher_model=teacher,
        pad_token_id=0,
        device=torch.device("cpu"),
        run_name="full_rkl_test",
        mode="full",
        step=1,
        max_tokens_cap=16,
        n_prompts=2,
        cum_supervised_tokens=0,
        cum_train_wall_s=0.0,
        t_sync_s=0.0,
        t_teacher_s=0.0,
        loss_mode="full_rkl",
        micro_batch_size=2,
    )
    assert metrics.grad_norm > 0.0
    assert torch.isfinite(torch.tensor(metrics.pg_loss))


def test_extract_sampled_logprobs_raises_on_missing_token():
    fake_out = type(
        "FakeOut",
        (),
        {
            "token_ids": [42],
            "logprobs": [{99: type("LP", (), {"logprob": -0.5})()}],
        },
    )()
    with pytest.raises(RuntimeError, match="missing from vLLM logprobs dict"):
        _extract_sampled_logprobs(fake_out)
