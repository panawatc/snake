import random
import numpy as np
from collections import deque
import torch

from model import LinearQNet, QTrainer, DEVICE

MEMORY_SIZE  = 100_000
BATCH_SIZE   = 1_000
LR           = 1e-3
GAMMA        = 0.9
EPSILON_START = 1.0
EPSILON_MIN   = 0.01
EPSILON_DECAY = 0.995   # multiplied each episode


class DQNAgent:
    def __init__(self, state_size=11, action_size=3):
        self.state_size  = state_size
        self.action_size = action_size
        self.memory      = deque(maxlen=MEMORY_SIZE)
        self.epsilon     = EPSILON_START
        self.n_games     = 0

        self.model   = LinearQNet(state_size, 256, action_size).to(DEVICE)
        self.trainer = QTrainer(self.model, lr=LR, gamma=GAMMA)

    # ------------------------------------------------------------------ #
    #  Memory                                                              #
    # ------------------------------------------------------------------ #

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # ------------------------------------------------------------------ #
    #  Training                                                            #
    # ------------------------------------------------------------------ #

    def train_short_memory(self, state, action, reward, next_state, done):
        """Train on a single transition (online)."""
        return self.trainer.train_step(
            np.array([state]),
            [action],
            [reward],
            np.array([next_state]),
            [done],
        )

    def train_long_memory(self):
        """Sample a random batch from replay buffer and train."""
        if len(self.memory) < BATCH_SIZE:
            batch = list(self.memory)
        else:
            batch = random.sample(self.memory, BATCH_SIZE)

        states, actions, rewards, next_states, dones = zip(*batch)
        return self.trainer.train_step(
            np.array(states),
            list(actions),
            list(rewards),
            np.array(next_states),
            list(dones),
        )

    # ------------------------------------------------------------------ #
    #  Action selection                                                    #
    # ------------------------------------------------------------------ #

    def get_action(self, state, training=True):
        """Epsilon-greedy action selection."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            q_values = self.model(state_t)
        return torch.argmax(q_values).item()

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def save(self, path='model.pth'):
        self.model.save(path)

    def load(self, path='model.pth'):
        self.model.load(path)
        self.epsilon = EPSILON_MIN  # assume loaded model is already trained
