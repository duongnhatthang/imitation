"""Scratch width students train both hidden layers without teacher weights."""

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy

from imitation.experiments.agnostic import task_pilot
from imitation.experiments.ftrl import policy_utils, run_experiment

from .test_capacity_runner import teachers  # noqa: F401
from .test_capacity_teacher import FAR, Clock


def teacher():
    return ActorCriticPolicy(
        spaces.Box(-1, 1, (4,), dtype=np.float32),
        spaces.Discrete(2),
        lambda _: 1e-3,
        net_arch=[64, 64],
    )


def test_scratch_uses_two_trainable_hidden_layers_and_no_teacher_weights():
    expert = teacher()
    before = th.random.get_rng_state().clone()
    student = policy_utils.create_scratch_policy(expert, hidden_width=8, seed=4100)
    assert th.equal(th.random.get_rng_state(), before)
    layers = [
        m for m in student.mlp_extractor.policy_net if isinstance(m, th.nn.Linear)
    ]
    assert [(m.in_features, m.out_features) for m in layers] == [(4, 8), (8, 8)]
    assert all(p.requires_grad for m in layers for p in m.parameters())
    assert all(p.requires_grad for p in student.action_net.parameters())
    assert all(not p.requires_grad for p in student.value_net.parameters())
    with th.no_grad():
        for p in expert.parameters():
            p.fill_(123)
    other = policy_utils.create_scratch_policy(expert, hidden_width=8, seed=4100)
    assert all(
        th.equal(v, other.state_dict()[k]) for k, v in student.state_dict().items()
    )
    different = policy_utils.create_scratch_policy(expert, hidden_width=8, seed=4101)
    assert not th.equal(student.action_net.weight, different.action_net.weight)


def test_scratch_paired_reset_and_checkpoint_preserve_all_actor_layers(tmp_path):
    student = policy_utils.create_scratch_policy(teacher(), hidden_width=4, seed=4100)
    initial = {k: v.clone() for k, v in student.state_dict().items()}
    bc = type("Trainer", (), {})()
    bc.policy = student
    bc.optimizer = th.optim.Adam([p for p in student.parameters() if p.requires_grad])
    th.manual_seed(7)
    run_experiment._paired_cold_reset(bc)
    for name, value in student.named_parameters():
        if (
            name.startswith(("mlp_extractor.policy_net.", "action_net."))
            and value.ndim == 2
        ):
            assert not th.equal(value, initial[name])
    path = tmp_path / "round-00001.pt"
    policy_utils.save_policy_checkpoint(path, student, compact=True)
    loaded = policy_utils.load_policy_checkpoint(path)
    assert {n for n, p in loaded.named_parameters() if p.requires_grad} == {
        n for n, p in student.named_parameters() if p.requires_grad
    }
    assert all(
        th.equal(v, loaded.state_dict()[k]) for k, v in student.state_dict().items()
    )


def test_scratch_family_keeps_shared_data_identity_across_widths():
    shared = task_pilot._family_spec("CartPole-v1", "scratch-two-hidden", None, 64)
    small = task_pilot._family_spec("CartPole-v1", "scratch-two-hidden", 2, 64)
    large = task_pilot._family_spec("CartPole-v1", "scratch-two-hidden", 64, 64)
    assert shared.data_protocol == small.data_protocol == large.data_protocol
    assert small.scratch_width == 2 and large.scratch_width == 64
    assert "scratch-two-hidden" in shared.protocol
    assert small.run_restrictions == ("identity",)


def test_scratch_family_runs_existing_statewise_pipeline(teachers, tmp_path):
    import json

    from imitation.experiments.agnostic import restriction_pilot as rp

    expert = teachers["two_hidden_claimed"]
    data = tmp_path / "data"
    common = dict(
        env_name="CartPole-v1",
        seed=4100,
        deadline=FAR,
        job_limit_seconds=3600,
        clock=Clock(),
        learner_family="scratch-two-hidden",
        statewise_followup=True,
    )
    assert (
        task_pilot.prepare_data(data, expert, budget=3, baseline_episodes=2, **common)
        == 0
    )
    for method in ("ftl", "bc_prefix", "bc"):
        out = tmp_path / method
        assert (
            task_pilot.run_job(
                out,
                expert,
                data,
                method=method,
                restriction_id="identity",
                student_width=2,
                n_rounds=3,
                eval_interval=2,
                eval_initial_rounds=1,
                eval_episodes=2,
                **common,
            )
            == 0
        )
        result = json.loads((out / rp.RESULT_FILE).read_text())
        assert result["config"]["scratch"]["hidden_widths"] == [2, 2]
        assert not result["config"]["scratch"]["copied_teacher_weights"]
        assert result["config"]["scratch"]["learning_rate"] == 0.001
        rows = [r for r in result["records"] if r.get("d_eval_size") is not None]
        assert [r["n_observations"] for r in rows] == (
            [3] if method == "bc" else [0, 1, 2, 3]
        )
        policy = policy_utils.load_policy_checkpoint(out / rows[-1]["checkpoint"])
        assert all(
            p.requires_grad for p in policy.mlp_extractor.policy_net.parameters()
        )
