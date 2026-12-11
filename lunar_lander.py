import argparse
import json
import math
import os
from pathlib import Path

import gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

DEFAULT_ENV_ID = "LunarLander-v2"

def make_env(env_id=DEFAULT_ENV_ID, env_kwargs=None, seed=None):
    env=gym.make(env_id, **(env_kwargs or {}))
    if seed is not None:
        env.seed(seed)
        env.action_space.seed(seed)
    return env

class _EnvFactory:
    """Picklable environment factory for SubprocVecEnv workers."""

    def __init__(self, env_id, env_kwargs, seed):
        self.env_id = env_id
        self.env_kwargs = env_kwargs
        self.seed = seed

    def __call__(self):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        torch.set_num_threads(1)
        return make_env(self.env_id, self.env_kwargs, seed=self.seed)


def resolve_n_envs(n_envs):
    if n_envs is None:
        return 1
    n_envs = int(n_envs)
    if n_envs <= 0:
        return max(1, os.cpu_count() or 1)
    return n_envs


def make_training_env(env_id, env_kwargs, n_envs, seed):
    """Create a single monitored env or vectorized SubprocVecEnv."""
    if n_envs <= 1:
        return Monitor(make_env(env_id, env_kwargs, seed=seed))
    factories = [_EnvFactory(env_id, env_kwargs, seed + idx) for idx in range(n_envs)]
    return VecMonitor(SubprocVecEnv(factories))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env_id = getattr(args, "env_id", DEFAULT_ENV_ID) or DEFAULT_ENV_ID
    env_kwargs = getattr(args, "env_kwargs", {}) or {}
    n_envs = resolve_n_envs(getattr(args, "n_envs", 1))
    device = getattr(args, "device", "auto") or "auto"
    env = make_training_env(env_id, env_kwargs, n_envs, args.seed)

    try:
        steps_per_epoch = int(getattr(args, "steps_per_epoch", 4096) or 4096)
        total_timesteps = getattr(args, "total_timesteps", None)
        if total_timesteps is None:
            total_timesteps = args.epochs * steps_per_epoch
        if total_timesteps <= 0:
            raise ValueError("Timesteps must be positive")

        target_rollout = min(steps_per_epoch, total_timesteps)
        n_steps = max(2, target_rollout // n_envs)
        rollout_size = n_steps * n_envs

        batch_size = min(args.minibatch_size, rollout_size)
        if batch_size <= 1:
            raise ValueError("batch_size must be greater than 1")

        def lr_schedule(progress_remaining):
            return 3e-4 * (0.15 + 0.85 * progress_remaining)

        print(
            f"Training config: env={env_id}, device={device}, n_envs={n_envs}, "
            f"n_steps={n_steps} (rollout={rollout_size}), batch_size={batch_size}"
        )

        resume_from = getattr(args, "resume", None)
        if resume_from:
            model = PPO.load(resume_from, env=env, device=device)
            print(f"Resuming: {resume_from}")
        else:
            model = PPO(
                policy="MlpPolicy",
                env=env,
                learning_rate=lr_schedule,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=args.train_pi_iters,
                gamma=0.999,
                gae_lambda=0.98,
                clip_range=0.2,
                target_kl=0.025,
                ent_coef=args.ent_coef,
                max_grad_norm=0.5,
                seed=args.seed,
                verbose=1,
                tensorboard_log="./logs",
                device=device,
            )

        checkpoint_callback = CheckpointCallback(
            save_freq=max(1, 10000 // n_envs),
            save_path="./checkpoints/",
            name_prefix="ppo_lunar_lander",
        )
        model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint_callback,
            reset_num_timesteps=(resume_from is None),
        )

        output_path = Path(args.output)
        if output_path.suffix != ".zip":
            output_path = output_path.with_suffix(".zip")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output_path))

        metadata_path = Path(f"{output_path}.meta.json")
        with metadata_path.open("w") as f:
            json.dump({"env_id": env_id, "env_kwargs": env_kwargs}, f, indent=2)

        print("Training Complete!")
        print(f"Timesteps: {model.num_timesteps}")
        print(f"Saved: {output_path}")
    finally:
        env.close()


def train_lunar_lander(
    total_timesteps=100_000,
    env_id=DEFAULT_ENV_ID,
    config=None,
    seed=1,
    steps_per_epoch=4096,
    minibatch_size=64,
    train_pi_iters=4,
    ent_coef=0.01,
    output="ppo_lunar_lander.zip",
    resume=None,
    n_envs=1,
    device="auto",
):
    args = argparse.Namespace(
        env_id=env_id,
        env_kwargs=config or {},
        epochs=math.ceil(total_timesteps / steps_per_epoch),
        total_timesteps=total_timesteps,
        steps_per_epoch=steps_per_epoch,
        minibatch_size=min(minibatch_size, total_timesteps),
        train_pi_iters=train_pi_iters,
        ent_coef=ent_coef,
        seed=seed,
        output=output,
        resume=resume,
        n_envs=n_envs,
        device=device,
    )
    train(args)


def _format_action(action, action_space):
    if isinstance(action_space, gym.spaces.Discrete):
        return int(np.asarray(action).item())
    return action


def evaluate(args):
    model_path = Path(args.model)
    if model_path.suffix.lower() == ".pt":
        raise ValueError("Need an SB3 .zip instead")

    if model_path.suffix.lower() != ".zip":
        model_path = Path(f"{model_path}.zip")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    metadata_path = Path(f"{model_path}.meta.json")
    metadata = {}
    if metadata_path.exists():
        with metadata_path.open("r") as f:
            metadata = json.load(f)

    env_id = getattr(args, "env_id", None) or metadata.get("env_id", DEFAULT_ENV_ID)
    env_kwargs = getattr(args, "env_kwargs", None)
    if env_kwargs is None:
        env_kwargs = metadata.get("env_kwargs", {})

    device = getattr(args, "device", "auto") or "auto"
    env = make_env(env_id, env_kwargs)
    try:
        model = PPO.load(str(model_path), env=env, device=device)

        def run_episodes(policy_fn):
            rows = []
            for episode in range(args.episodes):
                episode_seed = args.seed + episode
                env.seed(episode_seed)
                env.action_space.seed(episode_seed)
                obs = env.reset()

                ep_reward = 0.0
                ep_len = 0
                done = False
                while not done:
                    action = policy_fn(obs)
                    obs, reward, done, _ = env.step(_format_action(action, env.action_space))
                    ep_reward += float(reward)
                    ep_len += 1
                rows.append((episode_seed, ep_reward, ep_len))
            return rows

        def report(name, rows):
            if not rows:
                print(f"{name}: no episodes evaluated")
                return
            rewards = np.array([r for _, r, _ in rows], dtype=np.float64)
            lengths = np.array([l for _, _, l in rows], dtype=np.float64)
            solved = int(np.sum(rewards >= 200.0))
            print(
                f"{name}: mean_reward={rewards.mean():.2f} +/- {rewards.std():.2f}, "
                f"min={rewards.min():.2f}, max={rewards.max():.2f}, "
                f"mean_len={lengths.mean():.1f}, "
                f"solved(>=200)={solved}/{len(rows)} ({solved / len(rows):.1%})"
            )

        ppo_rows = run_episodes(lambda obs: model.predict(obs, deterministic=True)[0])
        report("Greedy PPO", ppo_rows)

        random_rows = run_episodes(lambda _: env.action_space.sample())
        report("Random baseline", random_rows)
    finally:
        env.close()


def evaluate_lunar_lander(
    model="ppo_lunar_lander.zip",
    episodes=10,
    seed=1,
    env_id=None,
    config=None,
    device="auto",
):
    args = argparse.Namespace(
        model=model,
        episodes=episodes,
        seed=seed,
        env_id=env_id,
        env_kwargs=config,
        device=device,
    )
    evaluate(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--steps-per-epoch", type=int, default=4096)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--train-pi-iters", type=int, default=4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-envs", type=int, default=1, help="Parallel env workers (0 = all CPU cores)")
    parser.add_argument("--device", default="auto", help="PyTorch device (auto, cpu, cuda)")
    parser.add_argument("--output", default="ppo_lunar_lander.zip")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--model", default="ppo_lunar_lander.zip")
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    if args.eval:
        if args.episodes <= 0:
            parser.error("--episodes must be positive")
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

# FROM SCRATCH
# poetry run python lunar_lander.py --total-timesteps 100000

# RESUME TRAINING
# poetry run python lunar_lander.py --total-timesteps 50000 \
#     --resume ppo_lunar_lander.zip \
#     --output ppo_lunar_lander.zip

# EVALUATE
# poetry run python lunar_lander.py --eval --episodes 30 --seed 42
