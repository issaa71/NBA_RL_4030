"""
bcq_agent.py
============
Batch-Constrained Q-Learning (BCQ) agent for discrete action spaces.

BCQ addresses offline RL by constraining the policy to only consider actions
that the behavior policy (NBA players) would plausibly take. It trains a
behavior cloning model alongside the Q-network and masks out unlikely actions
during action selection.

Key difference from CQL:
- CQL penalizes Q-values for OOD actions in the LOSS (soft constraint)
- BCQ masks OOD actions during ACTION SELECTION (hard constraint)

Reference: Fujimoto et al., "Off-Policy Deep Reinforcement Learning without
Exploration" (ICML 2019), discrete variant.

AISE 4030 - Group 11
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from replay_buffer import ReplayBuffer


class BCQAgent:
    """
    Discrete BCQ agent with per-entity Q-network architecture.

    Trains two networks:
    1. Q-network (same per-entity architecture as DQN/Dueling)
    2. Behavior cloning network (predicts action probabilities from state)

    During action selection, masks out actions where the BC model assigns
    probability below threshold * max_probability.

    Args:
        config (dict): Full configuration dictionary.
        device (torch.device): Device for tensors.
    """

    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.dqn_cfg = config["dqn"]
        self.net_cfg = config["network"]

        self.gamma = self.dqn_cfg["gamma"]
        self.batch_size = self.dqn_cfg["batch_size"]
        self.grad_clip = self.dqn_cfg["grad_clip"]
        self.target_update_freq = self.dqn_cfg["target_update_freq"]
        self.n_step = self.dqn_cfg.get("n_step", 1)

        # BCQ threshold: only consider actions with BC prob > threshold * max_prob
        self.bcq_threshold = config.get("bcq", {}).get("threshold", 0.3)

        # CQL can be used alongside BCQ
        self.cql_alpha = config.get("cql", {}).get("alpha", 0.0)

        # Epsilon schedule
        self.epsilon = self.dqn_cfg["epsilon_start"]
        self.epsilon_end = self.dqn_cfg["epsilon_end"]
        self.epsilon_decay_episodes = self.dqn_cfg.get("epsilon_decay_episodes", 10000)

        state_dim = self.net_cfg["state_dim"]
        action_dim = self.net_cfg["action_dim"]

        # Q-networks (per-entity architecture)
        from dueling_q_network import build_dueling_q_network
        self.online_net = build_dueling_q_network(config, device)
        self.target_net = build_dueling_q_network(config, device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        # Behavior cloning network: predicts P(action | state)
        # Simple MLP that takes full state and outputs action probabilities
        continuous_dim = self.net_cfg.get("continuous_dim", state_dim)
        self.bc_net = nn.Sequential(
            nn.Linear(continuous_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        ).to(device)

        # Optimizers
        lr = self.dqn_cfg["learning_rate"]
        self.q_optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.bc_optimizer = torch.optim.Adam(self.bc_net.parameters(), lr=lr)

        self.loss_fn = nn.SmoothL1Loss()

        # Replay buffer
        buffer_cap = self.dqn_cfg["replay_buffer_capacity"]
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_cap, state_dim=state_dim,
            n_step=self.n_step, gamma=self.gamma
        )

        self.episode_count = 0
        self.update_count = 0

    def choose_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Choose action using BCQ: mask unlikely actions, then pick best Q-value.

        During training with epsilon > 0, occasionally takes random action
        from the ALLOWED set (not fully random).

        Args:
            state (np.ndarray): Current state.
            training (bool): If True, use epsilon-greedy over allowed actions.

        Returns:
            int: Selected action.
        """
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.online_net(state_t)

            # Get BC probabilities (only use continuous features)
            continuous_dim = self.net_cfg.get("continuous_dim", self.net_cfg["state_dim"])
            bc_input = state_t[:, :continuous_dim]
            bc_logits = self.bc_net(bc_input)
            bc_probs = F.softmax(bc_logits, dim=1)

            # BCQ mask: only allow actions with prob > threshold * max_prob
            max_prob = bc_probs.max(dim=1, keepdim=True)[0]
            mask = (bc_probs >= self.bcq_threshold * max_prob).float()

            # Apply mask: set masked Q-values to -inf
            masked_q = q_values + (1 - mask) * (-1e8)

        if training and np.random.random() < self.epsilon:
            # Random from allowed actions
            allowed = mask[0].cpu().numpy().astype(bool)
            allowed_actions = np.where(allowed)[0]
            if len(allowed_actions) == 0:
                return int(np.random.randint(0, self.net_cfg["action_dim"]))
            return int(np.random.choice(allowed_actions))

        return int(masked_q.argmax(dim=1).item())

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self) -> Optional[float]:
        """
        Perform one update step: Q-network + behavior cloning.

        Returns:
            Optional[float]: Combined loss value, or None if buffer not ready.
        """
        min_size = self.dqn_cfg.get("min_replay_size", 500)
        if not self.replay_buffer.is_ready(min_size):
            return None

        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size, self.device)

        # --- Q-network update (Double DQN + optional CQL) ---
        all_q = self.online_net(states)
        q_taken = all_q.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # BCQ-constrained next action selection
            next_q_online = self.online_net(next_states)
            continuous_dim = self.net_cfg.get("continuous_dim", self.net_cfg["state_dim"])
            bc_input_next = next_states[:, :continuous_dim]
            bc_logits_next = self.bc_net(bc_input_next)
            bc_probs_next = F.softmax(bc_logits_next, dim=1)
            max_prob_next = bc_probs_next.max(dim=1, keepdim=True)[0]
            mask_next = (bc_probs_next >= self.bcq_threshold * max_prob_next).float()

            # Mask then select best action
            masked_next_q = next_q_online + (1 - mask_next) * (-1e8)
            best_actions = masked_next_q.argmax(dim=1, keepdim=True)

            next_q_target = self.target_net(next_states)
            max_next_q = next_q_target.gather(1, best_actions).squeeze(1)
            gamma_n = self.gamma ** self.n_step
            targets = rewards + gamma_n * max_next_q * (1.0 - dones)

        td_loss = self.loss_fn(q_taken, targets)

        # Optional CQL penalty
        if self.cql_alpha > 0:
            cql_penalty = (torch.logsumexp(all_q, dim=1).mean() - q_taken.mean())
            q_loss = td_loss + self.cql_alpha * cql_penalty
        else:
            q_loss = td_loss

        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.q_optimizer.step()

        # --- Behavior cloning update ---
        bc_input = states[:, :continuous_dim]
        bc_logits = self.bc_net(bc_input)
        bc_loss = F.cross_entropy(bc_logits, actions.long())

        self.bc_optimizer.zero_grad()
        bc_loss.backward()
        self.bc_optimizer.step()

        self.update_count += 1
        return q_loss.item()

    def decay_epsilon(self):
        """Linear epsilon decay."""
        if self.episode_count < self.epsilon_decay_episodes:
            self.epsilon = self.dqn_cfg["epsilon_start"] - \
                (self.dqn_cfg["epsilon_start"] - self.epsilon_end) * \
                (self.episode_count / self.epsilon_decay_episodes)
        else:
            self.epsilon = self.epsilon_end

    def on_episode_end(self):
        """Called at end of each episode."""
        self.episode_count += 1
        self.decay_epsilon()

        if self.episode_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, path: str):
        """Save model weights."""
        torch.save({
            'online_net': self.online_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'bc_net': self.bc_net.state_dict(),
            'episode_count': self.episode_count,
            'epsilon': self.epsilon,
        }, path)

    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.online_net.load_state_dict(checkpoint['online_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        if 'bc_net' in checkpoint:
            self.bc_net.load_state_dict(checkpoint['bc_net'])
        self.episode_count = checkpoint.get('episode_count', 0)
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
