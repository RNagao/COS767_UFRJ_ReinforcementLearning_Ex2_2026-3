"""DQN (Mnih et al. 2015): replay buffer, Q-networks and training loop.

These are skeletons: signatures may be changed, as long as the experiments of the statement can be
run. Use only PyTorch / NumPy building blocks (nn.Linear, nn.Conv2d, optimizers, losses); do not
use ready-made RL libraries (Stable-Baselines3, TorchRL, CleanRL, ...).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms import v2

class ReplayBuffer:
    """Uniform experience replay with fixed capacity (oldest transitions are overwritten).

    Stores transitions (obs, action, reward, next_obs, done) as NumPy arrays and samples
    mini-batches uniformly at random. For stacked uint8 frames, mind the memory: an 84x84x4
    state is 28 kB, so storing obs and next_obs separately costs 56 kB per transition.
    """

    def __init__(self, capacity: int, obs_shape: tuple, obs_dtype, seed=None):
        self.obs = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity,), dtype=np.int64)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.done = np.empty((capacity,), dtype=np.bool)
        self.capacity = capacity
        self.write_idx = 0
        self.buffer_size = 0
        self.rand = np.random.default_rng(seed)

    def add(self, obs, action: int, reward: float, next_obs, done: bool):
        self.obs[self.write_idx] = obs
        self.actions[self.write_idx] = action
        self.rewards[self.write_idx] = reward
        self.next_obs[self.write_idx] = next_obs
        self.done[self.write_idx] = done
        if self.buffer_size < self.capacity:
            self.buffer_size += 1
        self.write_idx += 1
        if self.write_idx == self.capacity:
            self.write_idx = 0

    def sample(self, batch_size: int):
        """Returns arrays (obs, actions, rewards, next_obs, dones), each with batch_size rows."""
        samples = self.rand.integers(self.buffer_size, size=batch_size)
        return (self.obs[samples],
                 self.actions[samples],
                 self.rewards[samples],
                 self.next_obs[samples],
                 self.done[samples])


class MLPQNetwork(nn.Module):
    """Q-network for the compact state: (B, 114) float -> (B, n_actions).

    `hidden` is the size of the last hidden layer, which must match the CNN's (see the
    statement) so the learned representations can be compared.
    """

    def __init__(self, n_inputs: int, n_actions: int, hidden: int = 512):
        super().__init__()
        self.linear_0 = nn.Linear(n_inputs, hidden)
        self.linear_1 = nn.Linear(hidden, hidden)
        self.linear_2 = nn.Linear(hidden, n_actions)
        self.relu = nn.ReLU()

    def hidden_layers(self, x: torch.Tensor) -> torch.Tensor:
        h_0 = self.relu(self.linear_0(x))
        h_1 = self.relu(self.linear_1(h_0))
        return h_1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_1 = self.hidden_layers(x)
        h_2 = self.linear_2(h_1)
        return h_2


class CNNQNetwork(nn.Module):
    """Q-network for the raw state: (B, stack, H, W) uint8 frames -> (B, n_actions).

    The Nature architecture is a good starting point. `hidden` is the size of the last hidden
    layer (512 in the article).
    """

    def __init__(self, in_shape: tuple, n_actions: int, hidden: int = 512):
        super().__init__()
        self.conv_0 = nn.Conv2d(in_shape[0], 32, 8, stride=4)
        self.conv_1 = nn.Conv2d(32, 64, 4, stride=2)
        self.conv_2 = nn.Conv2d(64, 64, 3, stride=1)
        self.linear_0 = nn.Linear(3136, hidden)
        self.linear_1 = nn.Linear(hidden, n_actions)
        self.relu = nn.ReLU()
        self.normalize = v2.ToDtype(torch.float32, scale=True)

    def hidden_layers(self, x: torch.Tensor) -> torch.Tensor:
        h_0 = self.relu(self.conv_0(self.normalize(x)))
        h_1 = self.relu(self.conv_1(h_0))
        h_2 = self.relu(self.conv_2(h_1))
        h_3 = self.relu(self.linear_0(h_2.flatten(start_dim=1)))
        return h_3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_3 = self.hidden_layers(x)
        h_4 = self.linear_1(h_3)
        return h_4


@dataclass
class DQNConfig:
    total_steps: int = 500_000  # agent steps (x4 emulator frames with frameskip 4)
    buffer_size: int = 100_000
    batch_size: int = 32
    lr: float = 1e-4
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.1
    eps_decay_steps: int = 100_000  # linear decay from eps_start to eps_end
    learning_starts: int = 10_000  # steps of experience before the first update
    train_freq: int = 4  # agent steps between gradient updates
    target_update: int = 1_000  # agent steps between target-network updates
    clip_reward: bool = True
    seed: int = 0
    device: str = "cpu"  # "cuda" or "mps" if available
    q_log_freq: int = 5_000
    q_mean_test_size: int = 5_000


def train(env, q_net: nn.Module, cfg: DQNConfig, log_path: Path | None = None):
    """Train q_net on env with DQN and return (q_net, history).

    Must implement: epsilon-greedy exploration, the replay buffer, a target network updated every
    cfg.target_update steps, reward clipping to {-1, 0, 1}, and the TD target
    r + gamma * (1 - done) * max_a' Q_target(s', a'). Treat info["life_lost"] as terminal in the
    target (but keep playing until the episode ends).

    history should hold what the statement's metrics need, e.g. the return and length of each
    episode, and the average max_a Q(s, a) over a fixed set of held-out states along training.
    """

    rand = np.random.default_rng(cfg.seed)
    obs, info = env.reset(seed=cfg.seed)
    q_net.to(cfg.device)
    target_q_net = copy.deepcopy(q_net)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg.lr)
    replay_buffer = ReplayBuffer(capacity=cfg.buffer_size, obs_shape=obs.shape, obs_dtype=obs.dtype, seed=cfg.seed)
    eps_delta = cfg.eps_start - cfg.eps_end

    train_data = {
        "ep_rewards": [],
        "ep_finish_step": [],
        "ep_time": [],
        "q_mean": [],
        "q_finish_step": [],
        "q_time": []
    }

    q_log_obs = []
    for t in range(cfg.q_mean_test_size):
        q_log_obs.append(obs)
        a = rand.integers(env.action_space.n)
        next_obs, r, term, trunc, info = env.step(a)
        obs = next_obs
        if term or trunc:
            obs, info = env.reset()

    q_mean_obs = torch.as_tensor(np.stack(q_log_obs)).to(cfg.device)
    obs, info = env.reset(seed=cfg.seed)
    total_reward = 0
    start_time = time.time()

    print(f"\n\nTRAIN START\nDevice: {cfg.device}\nTotal Steps: {cfg.total_steps}\n\n")

    for t in range(cfg.total_steps):
        e = cfg.eps_start - (eps_delta * (t / cfg.eps_decay_steps)) if t < cfg.eps_decay_steps else cfg.eps_end
        if rand.random() < e:
            a = rand.integers(env.action_space.n)
        else:
            with torch.no_grad():
                a = q_net(torch.as_tensor(obs).to(cfg.device).unsqueeze(0)).argmax(dim=1).item()
        next_obs, r, term, trunc, info = env.step(a)
        done = term or info["life_lost"]
        r_clip = np.clip(r, -1, 1) if cfg.clip_reward else r
        replay_buffer.add(obs, a,  r_clip, next_obs, done)

        obs = next_obs
        total_reward += r

        if term or trunc:
            print(f"[{t}/{cfg.total_steps}] DONE - EP Reward: {total_reward}")

            obs, info = env.reset()
            train_data["ep_rewards"].append(total_reward)
            train_data["ep_finish_step"].append(t)
            train_data["ep_time"].append(time.time() - start_time)

            total_reward = 0

        if t % cfg.q_log_freq == 0:
            with torch.no_grad():
                Q = q_net(q_mean_obs)

            q_mean = Q.max(dim=1).values.mean().item()
            train_data["q_mean"].append(q_mean)
            train_data["q_finish_step"].append(t)
            train_data["q_time"].append(time.time() - start_time)

            print(f"[{t}/{cfg.total_steps}] Q_mean: {q_mean}")

        if t >= cfg.learning_starts and t % cfg.train_freq == 0:
            samples = replay_buffer.sample(cfg.batch_size)
            obss = torch.as_tensor(samples[0]).to(cfg.device)
            actions = torch.as_tensor(samples[1]).to(cfg.device)
            rewards = torch.as_tensor(samples[2]).to(cfg.device)
            nexts_obs = torch.as_tensor(samples[3]).to(cfg.device)
            dones = torch.as_tensor(samples[4]).float().to(cfg.device)
            with torch.no_grad():
                y = rewards + cfg.gamma * (1 - dones) * target_q_net(nexts_obs).max(dim=1).values
            preds = q_net(obss)
            preds_gather = preds.gather(1, actions.unsqueeze(1)).squeeze(1)

            loss = torch.nn.functional.smooth_l1_loss(preds_gather, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print(f"[{t}/{cfg.total_steps}] Loss: {loss.item()}")

        if t % cfg.target_update == 0:
            target_q_net.load_state_dict(q_net.state_dict())

    if log_path is not None:
        log_path.mkdir(parents=True, exist_ok=True)
        torch.save(q_net.state_dict(), log_path / "model.pth")
        with open(log_path / "train_data.json", "w") as f:
            json.dump(train_data, f)

    return q_net, train_data