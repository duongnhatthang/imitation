"""Expert training and trajectory collection for FTRL experiments.

Supports three expert sourcing strategies:
- Classical MDPs: Train PPO with MlpPolicy [64,64] and cache.
- Atari Tier 1: Download pre-trained PPO from HuggingFace model zoo.
- Atari Tier 2/3: Train PPO with CnnPolicy and cache.
"""

import logging
import pathlib
from typing import List

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.vec_env import VecEnv

from imitation.data import rollout, types

from . import env_utils

logger = logging.getLogger(__name__)


def load_width_teacher(env_name, cache_dir, device="cpu"):
    """Load a qualified width-64 Atari teacher, checking its recorded identity."""
    import hashlib
    import json

    from imitation.experiments.agnostic import capacity_policy
    from imitation.experiments.ftrl import eval_utils, policy_utils

    root = pathlib.Path(cache_dir) / env_name
    metadata = json.loads((root / "capacity_teacher.json").read_text())
    qualification = metadata.get("qualification", {})
    if (
        metadata.get("status") != "qualified"
        or metadata.get("env") != env_name
        or qualification.get("episodes", 0) < 50
        or qualification.get("action_mismatches") != 0
        or qualification.get("logit_close") is not True
        or qualification.get("episode_rule") != eval_utils.ATARI_EPISODE_RULE
    ):
        raise ValueError(f"Width teacher is not qualified: {env_name}")
    path = root / "capacity_teacher.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["checkpoint_sha256"]:
        raise ValueError("Width teacher checkpoint digest differs")
    teacher = policy_utils.load_policy_checkpoint(path, device=device)
    if (
        capacity_policy.state_sha256(teacher) != metadata["teacher_state_sha256"]
        or capacity_policy.encoder_sha256(teacher) != metadata["encoder_sha256"]
        or capacity_policy.teacher_architecture(teacher) != metadata["architecture"]
    ):
        raise ValueError("Width teacher state or architecture differs")
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    teacher.eval()
    teacher.width_teacher_provenance = metadata
    return teacher


def prepare_width_teacher(env_name, source_cache, output_cache, episodes=50):
    """Recover and qualify an equivalent teacher on a shared Atari rollout.

    The reference and recovered teacher are compared at every visited state.
    Zero action differences mean the same trace is an evaluation of both
    deterministic policies. Stored returns are not a global-optimality claim.
    Only a successful evaluation of at least 50 episodes releases a teacher.
    """
    import hashlib
    import json
    import os
    import time

    import torch as th
    from stable_baselines3.common.vec_env import VecTransposeImage

    from imitation.experiments.agnostic import capacity_policy
    from imitation.experiments.ftrl import atari_utils, eval_utils, policy_utils

    source = pathlib.Path(source_cache) / env_name / "model.zip"
    root = pathlib.Path(output_cache) / env_name
    device = f"cuda:{th.cuda.current_device()}" if th.cuda.is_available() else "cpu"
    if (root / "capacity_teacher.json").exists():
        return load_width_teacher(
            env_name, output_cache, device
        ).width_teacher_provenance
    if not source.is_file():
        raise ValueError(f"Missing pretrained source checkpoint: {source}")
    root.mkdir(parents=True, exist_ok=False)
    env = VecTransposeImage(atari_utils.make_atari_venv(env_name, 1, seed=17001))
    metadata = dict(
        env=env_name,
        status="preparing",
        teacher_width=64,
        pid=os.getpid(),
        started=time.time(),
        episodes_completed=0,
        episodes_total=episodes,
        recovery="ReLU(z)-ReLU(-z); zero-padded width-64 hidden layer",
        cnn_training_steps=0,
        head_training_steps=0,
    )
    record = root / "capacity_teacher.json"
    record.write_text(json.dumps(metadata, indent=2))
    try:
        reference = PPO.load(source, env=env, device=device).policy.eval()
        teacher = atari_utils.make_width_teacher(reference)
        step_wait = env.step_wait

        def counted_wait():
            result = step_wait()
            if eval_utils.complete_episode(result[2][0], result[3][0], True):
                metadata["episodes_completed"] += 1
                record.write_text(json.dumps(metadata, indent=2))
            return result

        env.step_wait = counted_wait
        evaluation = eval_utils.eval_policy_rollout(
            teacher,
            env,
            n_episodes=episodes,
            expert_policy=reference,
            episode_seeds=list(range(17001, 17001 + episodes)),
        )
        obs = evaluation.rollout_batch.obs
        max_error = 0.0
        logit_close = True
        with th.no_grad():
            for start in range(0, len(obs), 128):
                x = th.as_tensor(obs[start : start + 128], device=device)
                expected = reference.get_distribution(x).distribution.logits
                actual = teacher.get_distribution(x).distribution.logits
                max_error = max(max_error, float((actual - expected).abs().max()))
                logit_close = logit_close and bool(
                    th.allclose(actual, expected, rtol=1e-5, atol=1e-5)
                )
        mismatches = int(
            np.count_nonzero(
                evaluation.rollout_batch.expert_actions
                != evaluation.rollout_batch.learner_actions
            )
        )
        qualification = dict(
            episode_rule=eval_utils.ATARI_EPISODE_RULE,
            device=device,
            gpu_name=th.cuda.get_device_name() if th.cuda.is_available() else None,
            torch_version=th.__version__,
            episodes=episodes,
            truncated_episodes=sum(evaluation.episode_truncated),
            max_episode_base_frames=10000,
            steps=evaluation.n_steps,
            action_mismatches=mismatches,
            logit_close=logit_close,
            max_logit_error=max_error,
            recovered_return=evaluation.mean_return,
            source_return_on_shared_trace=(
                evaluation.mean_return if mismatches == 0 else None
            ),
            comparison="same seeded environment trace; both argmax actions checked at every state",
        )
        checkpoint = root / "capacity_teacher.pt"
        policy_utils.save_policy_checkpoint(checkpoint, teacher, compact=True)
        metadata.update(
            status=(
                "qualified"
                if episodes >= 50 and mismatches == 0 and logit_close
                else "not_qualified"
            ),
            source_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            source_policy_sha256=capacity_policy.state_sha256(reference),
            source_encoder_sha256=capacity_policy.encoder_sha256(reference),
            encoder_sha256=capacity_policy.encoder_sha256(teacher),
            teacher_state_sha256=capacity_policy.state_sha256(teacher),
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            architecture=capacity_policy.teacher_architecture(teacher),
            qualification=qualification,
        )
        if metadata["encoder_sha256"] != metadata["source_encoder_sha256"]:
            metadata["status"] = "not_qualified"
        record.write_text(json.dumps(metadata, indent=2))
        if metadata["status"] != "qualified":
            raise ValueError(f"Teacher recovery did not qualify: {qualification}")
        restored = load_width_teacher(env_name, output_cache, device)
        with th.no_grad():
            x = th.as_tensor(obs[:128], device=device)
            th.testing.assert_close(
                restored.get_distribution(x).distribution.logits,
                teacher.get_distribution(x).distribution.logits,
                rtol=0,
                atol=0,
            )
        return metadata
    except Exception as error:
        metadata.update(status="not_qualified", error=str(error))
        record.write_text(json.dumps(metadata, indent=2))
        raise
    finally:
        env.close()


def get_or_train_expert(
    env_name: str,
    venv: VecEnv,
    cache_dir: pathlib.Path,
    rng: np.random.Generator,
    seed: int = 0,
) -> BasePolicy:
    """Load a cached expert, download from HuggingFace, or train with PPO.

    Routing logic:
    - If cached model exists on disk: load it.
    - If Atari tier 1 (hub_repo_id available): download from HuggingFace.
    - If Atari tier 2/3: train PPO with CnnPolicy.
    - If classical MDP: train PPO with MlpPolicy [64,64].

    Args:
        env_name: Gymnasium environment ID.
        venv: Vectorized environment.
        cache_dir: Directory for caching trained/downloaded expert models.
        rng: Random state.
        seed: Random seed for PPO training.

    Returns:
        A trained expert policy compatible with venv.
    """
    cache_path = pathlib.Path(cache_dir) / env_name.replace("/", "_")
    model_file = cache_path / "model.zip"

    # Load cached model if available
    if model_file.exists():
        logger.info(f"Loading cached expert from {model_file}")
        device = "auto" if env_utils.is_atari(env_name) else "cpu"
        model = PPO.load(model_file, env=venv, device=device)
        return model.policy

    if env_utils.is_atari(env_name):
        return _get_atari_expert(env_name, venv, cache_dir, seed)
    else:
        return _train_classical_expert(env_name, venv, cache_dir, rng, seed)


def _get_atari_expert(
    env_name: str,
    venv: VecEnv,
    cache_dir: pathlib.Path,
    seed: int,
) -> BasePolicy:
    """Get an Atari expert: download from hub or train."""
    from . import atari_utils

    config = atari_utils.ATARI_CONFIGS.get(env_name, {})

    if "hub_repo_id" in config:
        # Tier 1: download from HuggingFace
        model_path = atari_utils.download_hub_expert(env_name, cache_dir)
        model = PPO.load(model_path, env=venv)
    else:
        # Tier 2/3: train PPO with CnnPolicy
        ppo_timesteps = config.get("ppo_timesteps", 10_000_000)
        logger.info(
            f"Training PPO CnnPolicy expert for {env_name} "
            f"({ppo_timesteps} timesteps)"
        )
        train_venv = atari_utils.make_atari_venv(env_name, n_envs=8, seed=seed)
        model = PPO(
            "CnnPolicy",
            train_venv,
            n_steps=128,
            n_epochs=4,
            batch_size=256,
            learning_rate=2.5e-4,
            clip_range=0.1,
            vf_coef=0.5,
            ent_coef=0.01,
            seed=seed,
            verbose=0,
        )
        model.learn(total_timesteps=ppo_timesteps)
        train_venv.close()

        # Cache
        cache_path = cache_dir / env_name.replace("/", "_")
        cache_path.mkdir(parents=True, exist_ok=True)
        model.save(cache_path / "model.zip")
        logger.info(f"Saved Atari expert to {cache_path / 'model.zip'}")

    # Evaluate
    from stable_baselines3.common.evaluation import evaluate_policy

    mean_reward, std_reward = evaluate_policy(
        model.policy,
        venv,
        n_eval_episodes=10,
        deterministic=True,
    )
    logger.info(
        f"Expert quality for {env_name}: reward={mean_reward:.1f}±{std_reward:.1f}"
    )

    from .env_baselines import load_or_compute_baselines, validate_expert_quality

    rng = np.random.default_rng(seed)

    # Compute and cache baselines
    load_or_compute_baselines(env_name, venv, model.policy, cache_dir, rng)

    # Warn if expert quality is below reference
    is_ok, msg = validate_expert_quality(env_name, mean_reward)
    if not is_ok:
        logger.warning(f"WARNING: {msg}")

    return model.policy


def _train_classical_expert(
    env_name: str,
    venv: VecEnv,
    cache_dir: pathlib.Path,
    rng: np.random.Generator,
    seed: int,
) -> BasePolicy:
    """Train a classical MDP expert via chunked PPO + convergence detection."""
    from .expert_training import train_classical_expert_until_converged

    policy = train_classical_expert_until_converged(
        env_name=env_name,
        cache_dir=cache_dir,
        rng=rng,
        seed=seed,
    )

    # Compute and cache baselines on the caller's venv so downstream code
    # sees a consistent cache.
    from .env_baselines import load_or_compute_baselines, validate_expert_quality
    from .eval_utils import eval_policy_rollout

    baselines = load_or_compute_baselines(env_name, venv, policy, cache_dir, rng)
    res = eval_policy_rollout(policy, venv, n_episodes=20, deterministic=True)
    logger.info(
        f"Expert quality for {env_name}: reward={res.mean_return:.1f} "
        f"(baseline expert_return={baselines['expert_return']:.1f})"
    )
    is_ok, msg = validate_expert_quality(env_name, res.mean_return)
    if not is_ok:
        logger.warning(f"WARNING: {msg}")
    return policy


def make_expert_trajectories(
    expert: BasePolicy,
    venv: VecEnv,
    n_trajectories: int,
    rng: np.random.Generator,
) -> List[types.TrajectoryWithRew]:
    """Collect expert demonstration trajectories.

    Args:
        expert: The expert policy to roll out.
        venv: Vectorized environment.
        n_trajectories: Number of complete episodes to collect.
        rng: Random state.

    Returns:
        List of expert trajectories with rewards.
    """
    sample_until = rollout.make_sample_until(
        min_episodes=n_trajectories,
        min_timesteps=None,
    )
    trajectories = rollout.generate_trajectories(
        policy=expert,
        venv=venv,
        sample_until=sample_until,
        deterministic_policy=True,
        rng=rng,
    )
    return list(trajectories)


def _width_worker_init(gpu_queue):
    import torch as th

    th.set_num_threads(1)
    device = gpu_queue.get(timeout=30)
    if device is not None:
        th.cuda.set_device(device)


def _width_prepare_job(arguments):
    result = prepare_width_teacher(*arguments)
    print(f"qualified {result['env']}: {result['qualification']}", flush=True)
    return result


def main():
    """Prepare the authorized frozen-CNN width teachers from cached experts."""
    import argparse
    import concurrent.futures
    import multiprocessing

    from imitation.experiments.ftrl import env_utils

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-atari-width-teachers", action="store_true", required=True
    )
    parser.add_argument("--expert-cache-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-cache-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--envs",
        nargs="+",
        choices=env_utils.ENV_GROUPS["atari-zoo"],
        default=env_utils.ENV_GROUPS["atari-zoo"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    if args.workers < 1 or args.n_gpus < 1 or args.episodes < 50:
        parser.error(
            "Positive workers/GPUs and at least 50 qualification episodes are required"
        )
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    workers = min(args.workers, len(args.envs))
    for index in range(workers):
        queue.put(index % args.n_gpus)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_width_worker_init,
        initargs=(queue,),
    ) as pool:
        list(
            pool.map(
                _width_prepare_job,
                [
                    (env, args.expert_cache_dir, args.output_cache_dir, args.episodes)
                    for env in args.envs
                ],
            )
        )


if __name__ == "__main__":
    main()
