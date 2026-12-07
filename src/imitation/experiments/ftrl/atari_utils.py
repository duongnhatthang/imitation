"""Atari environment utilities for FTRL experiments.

Provides Atari game configs (3 tiers), vectorized env creation with standard
Atari wrappers, and HuggingFace model zoo downloads.
"""

import logging
import pathlib
import shutil
from typing import Dict

from stable_baselines3.common.vec_env import VecEnv, VecFrameStack

logger = logging.getLogger(__name__)

# Atari game configurations, organized by tier.
# Tier 1: HuggingFace model zoo (no training needed).
# Tier 2: Fast self-trained (~1-2M steps, ~30 min).
# Tier 3: Medium self-trained (~5-10M steps, ~2-5 hours).
ATARI_CONFIGS: Dict[str, dict] = {
    # Tier 1: HuggingFace model zoo
    "PongNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 1_000_000,
        "hub_repo_id": "sb3/ppo-PongNoFrameskip-v4",
        "hub_filename": "ppo-PongNoFrameskip-v4.zip",
    },
    "BreakoutNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 10_000_000,
        "hub_repo_id": "sb3/ppo-BreakoutNoFrameskip-v4",
        "hub_filename": "ppo-BreakoutNoFrameskip-v4.zip",
    },
    "SpaceInvadersNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 10_000_000,
        "hub_repo_id": "sb3/ppo-SpaceInvadersNoFrameskip-v4",
        "hub_filename": "ppo-SpaceInvadersNoFrameskip-v4.zip",
    },
    "BeamRiderNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 10_000_000,
        "hub_repo_id": "sb3/ppo-BeamRiderNoFrameskip-v4",
        "hub_filename": "ppo-BeamRiderNoFrameskip-v4.zip",
    },
    "QbertNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 10_000_000,
        "hub_repo_id": "sb3/ppo-QbertNoFrameskip-v4",
        "hub_filename": "ppo-QbertNoFrameskip-v4.zip",
    },
    "MsPacmanNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 10_000_000,
        "hub_repo_id": "sb3/ppo-MsPacmanNoFrameskip-v4",
        "hub_filename": "ppo-MsPacmanNoFrameskip-v4.zip",
    },
    "EnduroNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 10_000_000,
        "hub_repo_id": "sb3/ppo-EnduroNoFrameskip-v4",
        "hub_filename": "ppo-EnduroNoFrameskip-v4.zip",
    },
    "SeaquestNoFrameskip-v4": {
        "tier": 1,
        "ppo_timesteps": 10_000_000,
        "hub_repo_id": "sb3/ppo-SeaquestNoFrameskip-v4",
        "hub_filename": "ppo-SeaquestNoFrameskip-v4.zip",
    },
    # Tier 2: Fast self-trained
    "FreewayNoFrameskip-v4": {
        "tier": 2,
        "ppo_timesteps": 1_000_000,
    },
    "AtlantisNoFrameskip-v4": {
        "tier": 2,
        "ppo_timesteps": 2_000_000,
    },
    "DemonAttackNoFrameskip-v4": {
        "tier": 2,
        "ppo_timesteps": 2_000_000,
    },
    "CrazyClimberNoFrameskip-v4": {
        "tier": 2,
        "ppo_timesteps": 2_000_000,
    },
    # Tier 3: Medium self-trained
    "AsterixNoFrameskip-v4": {
        "tier": 3,
        "ppo_timesteps": 10_000_000,
    },
    "FrostbiteNoFrameskip-v4": {
        "tier": 3,
        "ppo_timesteps": 10_000_000,
    },
    "KangarooNoFrameskip-v4": {
        "tier": 3,
        "ppo_timesteps": 10_000_000,
    },
    "BankHeistNoFrameskip-v4": {
        "tier": 3,
        "ppo_timesteps": 10_000_000,
    },
}

# Short name -> full env ID mapping
_SHORT_NAMES: Dict[str, str] = {}
for _env_id in ATARI_CONFIGS:
    _short = _env_id.replace("NoFrameskip-v4", "")
    _SHORT_NAMES[_short] = _env_id


def make_width_teacher(expert_policy):
    """Insert an equivalent width-64 ReLU actor over the entire frozen CNN.

    For original logits ``z``, the new actor computes ``ReLU(z)-ReLU(-z)``.
    Two hidden units per action suffice; remaining hidden units are zero.
    No encoder, critic, source-policy tensor, or global RNG is modified.
    Numerical/action parity must still be qualified on the execution device.

    Args:
        expert_policy: Pretrained SB3 CNN policy with a direct linear actor.

    Returns:
        Plain SB3 CNN teacher with one width-64 actor, frozen and in eval mode.

    Raises:
        ValueError: If the source architecture cannot use this construction.
    """
    import torch as th
    from stable_baselines3.common.policies import ActorCriticCnnPolicy

    if (
        type(expert_policy) is not ActorCriticCnnPolicy
        or list(expert_policy.mlp_extractor.policy_net)
        or list(expert_policy.mlp_extractor.value_net)
        or not isinstance(expert_policy.action_net, th.nn.Linear)
        or expert_policy.use_sde
    ):
        raise ValueError("Width recovery requires a direct-logit Atari CNN policy")
    actions = int(expert_policy.action_space.n)
    if 2 * actions > 64:
        raise ValueError("Width 64 cannot hold two ReLU units per action")
    params = expert_policy._get_constructor_parameters()
    params.update(net_arch=dict(pi=[64], vf=[]), activation_fn=th.nn.ReLU)
    with th.random.fork_rng(devices=[]):
        th.manual_seed(0)
        teacher = ActorCriticCnnPolicy(**params)
    source = expert_policy.state_dict()
    state = teacher.state_dict()
    for name in state:
        if not name.startswith(("mlp_extractor.policy_net.", "action_net.")):
            if name not in source or state[name].shape != source[name].shape:
                raise ValueError(f"Source and recovered frozen state differ: {name}")
            state[name] = source[name].detach().cpu().clone()
    teacher.load_state_dict(state)
    with th.no_grad():
        hidden = teacher.mlp_extractor.policy_net[0]
        hidden.weight.zero_()
        hidden.bias.zero_()
        weight = expert_policy.action_net.weight.detach().cpu()
        bias = expert_policy.action_net.bias.detach().cpu()
        hidden.weight[:actions].copy_(weight)
        hidden.weight[actions : 2 * actions].copy_(-weight)
        hidden.bias[:actions].copy_(bias)
        hidden.bias[actions : 2 * actions].copy_(-bias)
        teacher.action_net.weight.zero_()
        teacher.action_net.bias.zero_()
        teacher.action_net.weight[:, :actions].copy_(th.eye(actions))
        teacher.action_net.weight[:, actions : 2 * actions].copy_(-th.eye(actions))
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    return teacher.to(expert_policy.device).eval()


def get_atari_env_id(name: str) -> str:
    """Convert a short game name to a full Atari env ID.

    Args:
        name: Short name (e.g. "Pong") or full ID ("PongNoFrameskip-v4").

    Returns:
        Full environment ID string.

    Raises:
        ValueError: If the name is not recognized.
    """
    if name in ATARI_CONFIGS:
        return name
    if name in _SHORT_NAMES:
        return _SHORT_NAMES[name]
    raise ValueError(
        f"Unknown Atari game: {name}. "
        f"Known short names: {sorted(_SHORT_NAMES.keys())}"
    )


# Hard per-episode step ceiling for Atari envs (in base frames, applied via a
# TimeLimit on the underlying env *before* AtariWrapper's frame-skip of 4, so the
# agent-step bound is ~MAX_EPISODE_STEPS / 4). Without this, a policy that learns
# to survive on a long-episode game (Seaquest, MsPacman) produces a
# never-terminating episode, and DAgger rollout collection — which waits for at
# least one *complete* episode (min_episodes=1) and has no step cap of its own —
# blocks the worker forever. The 10000-base-frame limit (~2500 agent steps)
# applies to the whole game, including across life losses. Strong policies can
# hit this finite-horizon cap; evaluation labels and truncation rates expose it.
DEFAULT_ATARI_MAX_EPISODE_STEPS = 10000


def make_atari_venv(
    env_name: str,
    n_envs: int,
    seed: int = 0,
    max_episode_steps: int = DEFAULT_ATARI_MAX_EPISODE_STEPS,
) -> VecEnv:
    """Create a vectorized Atari environment with standard wrappers.

    Applies: TimeLimit(max_episode_steps) -> AtariWrapper (frame skip, grayscale,
    resize 84x84) -> VecFrameStack(4).

    Args:
        env_name: Full Atari env ID (e.g. "PongNoFrameskip-v4").
        n_envs: Number of parallel environments.
        seed: Random seed.
        max_episode_steps: Hard per-episode ceiling in base frames, applied via a
            TimeLimit so no episode can run forever (see
            ``DEFAULT_ATARI_MAX_EPISODE_STEPS``). Pass ``None`` to disable (not
            recommended — risks an infinite-episode hang in rollout collection).

    Returns:
        A VecEnv ready for PPO training or FTRL experiments.
    """
    from stable_baselines3.common.env_util import make_atari_env

    env_kwargs = (
        {"max_episode_steps": max_episode_steps}
        if max_episode_steps is not None
        else None
    )
    venv = make_atari_env(env_name, n_envs=n_envs, seed=seed, env_kwargs=env_kwargs)
    venv = VecFrameStack(venv, n_stack=4)
    return venv


def download_hub_expert(
    env_name: str,
    cache_dir: pathlib.Path,
) -> pathlib.Path:
    """Download a pre-trained expert from HuggingFace model hub.

    Args:
        env_name: Full Atari env ID (e.g. "PongNoFrameskip-v4").
        cache_dir: Directory to cache downloaded models.

    Returns:
        Path to the downloaded .zip model file.

    Raises:
        ValueError: If the env has no hub_repo_id configured.
    """
    config = ATARI_CONFIGS.get(env_name)
    if config is None or "hub_repo_id" not in config:
        raise ValueError(
            f"No HuggingFace model available for {env_name}. "
            f"Tier 1 games only: "
            f"{[k for k, v in ATARI_CONFIGS.items() if v.get('hub_repo_id')]}"
        )

    cache_path = cache_dir / env_name.replace("/", "_")
    model_file = cache_path / "model.zip"

    if model_file.exists():
        logger.info(f"Using cached hub expert: {model_file}")
        return model_file

    from huggingface_sb3 import load_from_hub

    logger.info(f"Downloading expert from HuggingFace: {config['hub_repo_id']}")
    downloaded_path = load_from_hub(
        repo_id=config["hub_repo_id"],
        filename=config["hub_filename"],
    )

    # Copy to our cache structure
    cache_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded_path, model_file)
    logger.info(f"Cached hub expert to {model_file}")

    return model_file
