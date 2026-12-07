"""Width settings must reach every learner and retain distinct artifacts."""

import concurrent.futures
import dataclasses
import threading
import time

import numpy as np
import pytest
from stable_baselines3.common.policies import ActorCriticPolicy

from imitation.experiments.agnostic import capacity_policy
from imitation.experiments.ftrl import env_utils, policy_utils, run_experiment

from .test_eval50_fit_monitor import _config


def test_widths_have_distinct_result_and_checkpoint_paths(tmp_path):
    base = _config("ftl", tmp_path)
    configs = [
        dataclasses.replace(base, env_name="PongNoFrameskip-v4", student_width=w)
        for w in (32, 16, 8, 4)
    ]
    assert len({run_experiment._result_path(c) for c in configs}) == 4
    assert len({run_experiment._policy_path(c, 1) for c in configs}) == 4
    assert {run_experiment._config_metadata(c)["student_width"] for c in configs} == {
        32,
        16,
        8,
        4,
    }


@pytest.mark.parametrize(
    "changes",
    [
        dict(student_width=64),
        dict(student_width=3),
        dict(student_width=4),
        dict(student_width=4, env_name="PongNoFrameskip-v4", policy_mode="end_to_end"),
    ],
)
def test_invalid_width_configuration_refuses(tmp_path, changes):
    with pytest.raises(ValueError):
        dataclasses.replace(_config("ftl", tmp_path), **changes)


def test_fixed_bc_trains_and_saves_the_supplied_capacity_student(tmp_path):
    rng = np.random.default_rng(22)
    env = env_utils.make_env("CartPole-v1", 1, rng=rng)
    teacher = ActorCriticPolicy(
        env.observation_space,
        env.action_space,
        lambda _: 1e-3,
        net_arch=dict(pi=[64], vf=[]),
    )
    config = _config(
        "bc",
        tmp_path,
        n_rounds=2,
        eval_episodes=1,
        fit_max_steps=4,
        fit_max_epochs=2,
        fit_min_epochs=1,
    )

    def factory(expert):
        return capacity_policy.make_capacity_policy(
            expert, hidden_width=4, initialization_seed=config.seed
        )

    try:
        rows = run_experiment._run_bc(
            config,
            env,
            teacher,
            rng,
            dict(expert_return=100, random_return=10),
            policy_factory=factory,
        )
        restored = policy_utils.load_policy_checkpoint(rows[0]["checkpoint"])
        assert restored.capacity_spec["hidden_width"] == 4
        assert capacity_policy.encoder_sha256(
            restored
        ) == capacity_policy.encoder_sha256(teacher)
        assert all(
            not p.requires_grad for p in restored.features_extractor.parameters()
        )
    finally:
        env.close()


def test_width_grid_keeps_every_width_and_seed(tmp_path):
    import types

    args = types.SimpleNamespace(**dataclasses.asdict(_config("bc", tmp_path)))
    args.envs = ["PongNoFrameskip-v4"]
    args.algos = ["bc"]
    args.seeds = 2
    args.student_widths = [32, 16, 8, 4]
    configs = run_experiment.build_configs(args)
    assert {(c.student_width, c.seed) for c in configs} == {
        (w, s) for w in args.student_widths for s in range(2)
    }
    args.include_linear_control = True
    args.linear_expert_cache_dir = tmp_path / "original-experts"
    configs = run_experiment.build_configs(args)
    assert len(configs) == 10
    assert all(
        c.expert_cache_dir == args.linear_expert_cache_dir
        for c in configs
        if c.student_width is None
    )


def test_evaluation_admission_limit_serializes_memory_heavy_calls(monkeypatch):
    monkeypatch.setattr(
        run_experiment, "_EVALUATION_SLOTS", threading.BoundedSemaphore(1)
    )
    gate = threading.Barrier(2)
    counts = dict(active=0, peak=0)
    lock = threading.Lock()

    @run_experiment._bounded_evaluation
    def evaluate():
        with lock:
            counts["active"] += 1
            counts["peak"] = max(counts["peak"], counts["active"])
        time.sleep(0.03)
        with lock:
            counts["active"] -= 1
        return 42

    def call():
        gate.wait(timeout=2)
        return evaluate()

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda _: call(), range(2))) == [42, 42]
    assert counts["peak"] == 1


def test_preflight_validates_width_teacher_without_source_download(
    tmp_path, monkeypatch
):
    from imitation.experiments.ftrl import experts

    config = dataclasses.replace(
        _config("ftl", tmp_path), env_name="PongNoFrameskip-v4", student_width=4
    )
    calls = []
    monkeypatch.setattr(experts, "load_width_teacher", lambda *a, **kw: calls.append(a))
    monkeypatch.setattr(
        experts,
        "get_or_train_expert",
        lambda *a, **kw: pytest.fail(
            "width preflight must not download/train a source expert"
        ),
    )
    run_experiment._prepare_experts(
        [config, dataclasses.replace(config, student_width=8)]
    )
    assert calls == [(config.env_name, config.expert_cache_dir)]


def test_preflight_control_requires_pinned_source_in_its_own_cache(tmp_path):
    config = dataclasses.replace(
        _config("ftl", tmp_path), env_name="PongNoFrameskip-v4"
    )
    with pytest.raises(FileNotFoundError, match="Missing pinned Atari expert"):
        run_experiment._prepare_experts([config])


@pytest.mark.parametrize("fails", [False, True])
def test_evaluation_releases_image_memory_before_admitting_next_job(monkeypatch, fails):
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(run_experiment, "_EVALUATION_SLOTS", gate)
    cleaned = []

    def cleanup():
        assert not gate.acquire(blocking=False)
        cleaned.append(True)

    monkeypatch.setattr(run_experiment, "_free_memory", cleanup)

    @run_experiment._bounded_evaluation
    def evaluate():
        if fails:
            raise ValueError("evaluation failed")
        return 42

    if fails:
        with pytest.raises(ValueError, match="evaluation failed"):
            evaluate()
    else:
        assert evaluate() == 42
    assert cleaned == [True]
    assert gate.acquire(blocking=False)
    gate.release()
