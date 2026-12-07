"""Life-loss boundaries are not complete evaluation games."""

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.atari_wrappers import EpisodicLifeEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv

from imitation.experiments.ftrl import env_baselines, eval_utils


class Game(gym.Env):
    observation_space = gym.spaces.Box(0, 3, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.count = 0
        return np.array([0], dtype=np.float32), {}

    def step(self, action):
        self.count += 1
        return np.array([self.count], dtype=np.float32), 2.0, self.count == 3, False, {}


class Lives(EpisodicLifeEnv):
    real_done = True

    def __init__(self, env):
        gym.Wrapper.__init__(self, env)

    def reset(self, **kwargs):
        if self.real_done:
            return self.env.reset(**kwargs)
        return np.array([self.env.unwrapped.count], dtype=np.float32), {}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.real_done = terminated or truncated
        return obs, 1.0, True, truncated, info


class Policy:
    def predict(self, obs, deterministic=True):
        return np.zeros(len(obs), dtype=np.int64), None


def test_evaluation_counts_full_games_and_monitor_raw_returns():
    env = DummyVecEnv([lambda: Lives(Monitor(Game()))])
    try:
        result = eval_utils.eval_policy_rollout(Policy(), env, 2)
        assert result.episode_returns == [6.0, 6.0]
        assert result.episode_lengths == [3, 3]
        assert result.n_steps == 6
        assert result.reset_accounting["auto_resets"] == 6
    finally:
        env.close()


def test_uniform_random_baseline_uses_the_same_full_game_returns():
    env = DummyVecEnv([lambda: Lives(Monitor(Game()))])
    try:
        assert env_baselines.compute_random_return(env, n_episodes=2) == 6.0
    finally:
        env.close()


def test_streaming_baseline_preserves_return_and_weighted_self_ce():
    env = DummyVecEnv([lambda: Lives(Monitor(Game()))])
    policy = ActorCriticPolicy(
        env.observation_space,
        env.action_space,
        lambda _: 1e-3,
        net_arch=dict(pi=[], vf=[]),
    )
    try:
        expected = eval_utils.eval_policy_rollout(policy, env, 2, expert_policy=policy)
        actual = env_baselines._stream_expert_baseline(policy, env, 2, chunk=2)
        assert actual["expert_return"] == expected.mean_return == 6.0
        assert actual["expert_self_ce"] == pytest.approx(
            expected.current_round_ce, abs=1e-6
        )
        assert actual["expert_steps"] == expected.n_steps == 6
    finally:
        env.close()


def test_legacy_atari_baseline_is_preserved_and_recomputed(tmp_path):
    import json

    env = DummyVecEnv([lambda: Lives(Monitor(Game()))])
    policy = ActorCriticPolicy(
        env.observation_space,
        env.action_space,
        lambda _: 1e-3,
        net_arch=dict(pi=[], vf=[]),
    )
    directory = tmp_path / "BreakoutNoFrameskip-v4"
    directory.mkdir()
    old = json.dumps(
        dict(expert_return=-999, random_return=-1000, expert_self_ce=0.0)
    ).encode()
    (directory / "baselines.json").write_bytes(old)
    try:
        result = env_baselines.load_or_compute_baselines(
            "BreakoutNoFrameskip-v4", env, policy, tmp_path, np.random.default_rng(0)
        )
        assert result["expert_return"] == result["random_return"] == 6.0
        assert result["episode_rule"] == eval_utils.ATARI_EPISODE_RULE
        assert [p.read_bytes() for p in directory.glob("baselines.legacy-*.json")] == [
            old
        ]
    finally:
        env.close()


@pytest.mark.parametrize("method", ["ftl", "bc"])
def test_atari_runner_keeps_collection_rewards_out_of_evaluation(
    tmp_path, monkeypatch, method
):
    import dataclasses
    from imitation.experiments.ftrl import atari_utils, experts, run_experiment
    from .test_eval50_fit_monitor import _config

    class Ale:
        def __init__(self, env):
            self.env = env

        def lives(self):
            return 3 - self.env.count // 2

    class PixelGame(Game):
        observation_space = gym.spaces.Box(0, 255, shape=(84, 84, 4), dtype=np.uint8)

        def __init__(self):
            self.ale = Ale(self)
            self.count = 0

        def reset(self, *, seed=None, options=None):
            self.count = 0
            return np.zeros((84, 84, 4), dtype=np.uint8), {}

        def step(self, action):
            self.count += 1
            return (
                np.zeros((84, 84, 4), dtype=np.uint8),
                (10.0 if action else 1.0),
                self.count == 6,
                False,
                {},
            )

    monkeypatch.setattr(
        atari_utils,
        "make_atari_venv",
        lambda *a, **kw: DummyVecEnv([lambda: EpisodicLifeEnv(Monitor(PixelGame()))]),
    )
    monkeypatch.setattr(experts, "get_or_train_expert", lambda *a, **kw: Policy())
    monkeypatch.setattr(
        env_baselines,
        "load_or_compute_baselines",
        lambda *a, **kw: dict(expert_return=6, random_return=0),
    )
    monkeypatch.setattr(
        env_baselines, "validate_expert_quality", lambda *a: (True, "ok")
    )

    def fake_run(config, collection, *args, evaluation_venv=None, **kwargs):
        assert evaluation_venv is not None and evaluation_venv is not collection
        collection.reset()
        collection.step(np.array([1]))
        collection.step(np.array([1]))
        # The collection game now contains 20 reward and has lost one life.
        for _ in range(2):
            result = eval_utils.eval_policy_rollout(Policy(), evaluation_venv, 2)
            assert result.episode_returns == [6.0, 6.0]
        return [dict(round=0, episode_returns=result.episode_returns)]

    monkeypatch.setattr(
        run_experiment,
        "_run_dagger_variant" if method == "ftl" else "_run_bc",
        fake_run,
    )
    config = dataclasses.replace(
        _config(method, tmp_path), env_name="PongNoFrameskip-v4"
    )
    result = run_experiment.run_single(config)
    assert result["config"]["evaluation_environment"] == "separate from collection"
