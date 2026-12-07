"""Preserve the pretrained Atari function when adding a width-64 actor."""

import copy

import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticCnnPolicy

from imitation.experiments.agnostic import capacity_policy
from imitation.experiments.ftrl import atari_utils, policy_utils


def _source(actions=6, hidden=()):
    return ActorCriticCnnPolicy(
        spaces.Box(0, 255, shape=(4, 84, 84), dtype=np.uint8),
        spaces.Discrete(actions),
        lr_schedule=lambda _: 1e-3,
        net_arch=dict(pi=list(hidden), vf=[]),
        features_extractor_kwargs=dict(features_dim=32),
    )


@pytest.mark.parametrize("actions", [4, 6, 9, 18])
def test_width64_teacher_preserves_logits_encoder_source_and_rng(actions):
    source = _source(actions)
    before = copy.deepcopy(source.state_dict())
    observations = th.randint(0, 256, (8, 4, 84, 84), dtype=th.uint8)
    rng = th.get_rng_state().clone()
    teacher = atari_utils.make_width_teacher(source)
    assert th.equal(rng, th.get_rng_state())
    assert capacity_policy.teacher_architecture(teacher)["actor_hidden_widths"] == [64]
    assert teacher.activation_fn is th.nn.ReLU
    with th.no_grad():
        expected = source.action_net(source.extract_features(observations))
        actual = teacher.action_net(
            teacher.mlp_extractor.forward_actor(teacher.extract_features(observations))
        )
    th.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert th.equal(actual.argmax(1), expected.argmax(1))
    assert capacity_policy.encoder_sha256(teacher) == capacity_policy.encoder_sha256(
        source
    )
    assert all(
        th.equal(tensor, source.state_dict()[name]) for name, tensor in before.items()
    )
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not teacher.features_extractor.training


@pytest.mark.parametrize("width", [32, 16, 8, 4])
def test_recovered_teacher_supports_fresh_frozen_encoder_students(width, tmp_path):
    teacher = atari_utils.make_width_teacher(_source())
    student = capacity_policy.make_capacity_policy(
        teacher, hidden_width=width, initialization_seed=42
    )
    assert capacity_policy.encoder_sha256(student) == capacity_policy.encoder_sha256(
        teacher
    )
    assert student.capacity_spec["teacher_hidden_width"] == 64
    assert student.capacity_spec["hidden_width"] == width
    student.train()
    assert not student.features_extractor.training
    obs = th.randint(0, 256, (2, 4, 84, 84), dtype=th.uint8)
    loss = -student.get_distribution(obs).log_prob(th.tensor([0, 1])).mean()
    loss.backward()
    assert all(p.grad is None for p in student.features_extractor.parameters())
    path = tmp_path / "student.pt"
    policy_utils.save_policy_checkpoint(path, student, compact=True)
    restored = policy_utils.load_policy_checkpoint(path)
    th.testing.assert_close(
        restored.get_distribution(obs).distribution.logits,
        student.get_distribution(obs).distribution.logits,
        rtol=0,
        atol=0,
    )


def test_recovered_teacher_checkpoint_keeps_function_and_frozen_state(tmp_path):
    teacher = atari_utils.make_width_teacher(_source())
    path = tmp_path / "teacher.pt"
    policy_utils.save_policy_checkpoint(path, teacher, compact=True)
    restored = policy_utils.load_policy_checkpoint(path)
    assert not any(p.requires_grad for p in restored.parameters())
    assert capacity_policy.encoder_sha256(restored) == capacity_policy.encoder_sha256(
        teacher
    )
    capacity_policy.teacher_architecture(restored)


@pytest.mark.parametrize("actions,hidden", [(40, ()), (6, (64,))])
def test_teacher_conversion_refuses_incompatible_source(actions, hidden):
    with pytest.raises(ValueError):
        atari_utils.make_width_teacher(_source(actions, hidden))
