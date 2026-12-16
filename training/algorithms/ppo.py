"""PPO rollout collection, model updates and checkpoint handling."""
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import obs_as_tensor

from reward_system.config import GAMMA, MAX_EPISODE_SECONDS, STEP_PERIOD_MS

CHECKPOINT_NAME = "ppo.zip"
SPEED_GAE_LAMBDA = 0.98
MAX_EPISODE_STEPS = int(MAX_EPISODE_SECONDS * 1000 // STEP_PERIOD_MS) + 1


def initialize_model(env, seed, init_from=None):
    source = None
    if init_from is not None:
        source = load(init_from)
        if (source.observation_space != env.observation_space
                or source.action_space != env.action_space):
            raise ValueError("The initial PPO checkpoint has incompatible observations or actions.")
    model = PPO("MlpPolicy", env, gamma=GAMMA, seed=seed,
                device="cpu", n_steps=64, batch_size=64)
    if source is not None:
        model.policy.load_state_dict(source.policy.state_dict())
    return model


def load(path, env=None):
    return PPO.load(path, env=env, device="cpu")


def save(model, path):
    model.save(path)


def configure_training(model):
    model.set_logger(configure(format_strings=[]))


def update(model, batch):
    model.rollout_buffer = batch
    model.train()


def apply_speed_settings(model, rate, *, announce):
    if announce or model.learning_rate != rate or model.gae_lambda != SPEED_GAE_LAMBDA:
        model.learning_rate = rate
        model._setup_lr_schedule()
        model.gae_lambda = SPEED_GAE_LAMBDA
        print(f"PPO learning rate: {rate:g} | GAE lambda: {model.gae_lambda:g}", flush=True)


def training_settings(model):
    return {"gae_lambda": model.gae_lambda, "learning_rate": model.learning_rate}


class GenerationBatch:
    def __init__(self, env, model, attempts, *, bootstrap_timeouts):
        self.model = model
        self.bootstrap_timeouts = bootstrap_timeouts
        self.buffer = RolloutBuffer(
            attempts * MAX_EPISODE_STEPS, env.observation_space, env.action_space,
            device=model.device, gamma=model.gamma, gae_lambda=model.gae_lambda,
        )
        model.policy.set_training_mode(False)

    def select_action(self, observation):
        with torch.no_grad():
            self.action, self.value, self.log_prob = self.model.policy(
                obs_as_tensor(observation[None], self.model.device)
            )
        return self.action.item()

    def observe(self, observation, next_observation, reward, terminated, truncated, episode_start):
        self.model.num_timesteps += 1
        if truncated and not terminated and self.bootstrap_timeouts:
            with torch.no_grad():
                terminal_value = self.model.policy.predict_values(
                    obs_as_tensor(next_observation[None], self.model.device)
                ).item()
            reward += self.model.gamma * terminal_value
        if self.buffer.full:
            raise RuntimeError("Generation exceeded the rollout capacity.")
        self.buffer.add(
            observation, self.action.cpu().numpy(), np.array([reward]),
            np.array([episode_start]), self.value, self.log_prob,
        )

    def finish(self):
        # SB3 expects a full buffer. Trim unused capacity before its update.
        buffer = self.buffer
        buffer.buffer_size = buffer.pos
        buffer.full = True
        for name in (
            "observations", "actions", "rewards", "returns", "episode_starts",
            "values", "log_probs", "advantages",
        ):
            setattr(buffer, name, getattr(buffer, name)[:buffer.pos])
        # Collection ends at an episode boundary. Timeouts were handled above.
        buffer.compute_returns_and_advantage(torch.zeros(1), np.ones(1, dtype=bool))
        return buffer
