"""
Snake DQN Training Script
Usage:
  python train.py              # train from scratch
  python train.py --load       # continue training from model.pth
  python train.py --episodes 500
"""

import argparse
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend (saves to file)
import matplotlib.pyplot as plt

from snake_env import SnakeEnv
from agent import DQNAgent

MODEL_PATH = 'model.pth'
PLOT_PATH  = 'training.png'


def plot(scores, mean_scores, save_path=PLOT_PATH):
    plt.figure(figsize=(10, 4))
    plt.title('Snake DQN Training')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.plot(scores, alpha=0.4, color='steelblue', label='Score')
    plt.plot(mean_scores, color='steelblue', linewidth=2, label='Mean (100 ep)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def train(n_episodes=2000, load=False, save_every=100, log_every=10):
    env   = SnakeEnv()
    agent = DQNAgent()

    if load:
        agent.load(MODEL_PATH)

    scores      = []
    mean_scores = []
    best_score  = 0
    total_score = 0
    start_time  = time.time()

    print(f"{'Ep':>6}  {'Score':>6}  {'Best':>6}  {'Mean100':>8}  {'ε':>6}  {'Steps/s':>8}")
    print('-' * 60)

    for ep in range(1, n_episodes + 1):
        state = env.reset()
        ep_score = 0
        ep_steps = 0
        ep_start = time.time()

        while True:
            action    = agent.get_action(state)
            next_state, reward, done = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            agent.train_short_memory(state, action, reward, next_state, done)

            state     = next_state
            ep_score  = env.score
            ep_steps += 1

            if done:
                break

        # End of episode
        agent.train_long_memory()
        agent.decay_epsilon()
        agent.n_games += 1

        scores.append(ep_score)
        total_score += ep_score
        mean_score = np.mean(scores[-100:])
        mean_scores.append(mean_score)

        if ep_score > best_score:
            best_score = ep_score
            agent.save(MODEL_PATH)

        if ep % log_every == 0:
            elapsed = time.time() - ep_start
            steps_per_sec = ep_steps / max(elapsed, 1e-6)
            print(
                f"{ep:>6}  {ep_score:>6}  {best_score:>6}  "
                f"{mean_score:>8.2f}  {agent.epsilon:>6.3f}  {steps_per_sec:>8.0f}"
            )

        if ep % save_every == 0:
            plot(scores, mean_scores)
            print(f'  → Plot saved to {PLOT_PATH}')

    # Final save
    plot(scores, mean_scores)
    total_time = time.time() - start_time
    print('-' * 60)
    print(f'Done! {n_episodes} episodes in {total_time:.1f}s')
    print(f'Best score: {best_score}  |  Final mean (100 ep): {mean_scores[-1]:.2f}')
    print(f'Model saved to {MODEL_PATH}')
    print(f'Plot saved to  {PLOT_PATH}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=2000,
                        help='Number of training episodes (default: 2000)')
    parser.add_argument('--load', action='store_true',
                        help='Load existing model.pth and continue training')
    parser.add_argument('--save-every', type=int, default=100,
                        help='Save plot every N episodes (default: 100)')
    parser.add_argument('--log-every', type=int, default=10,
                        help='Print log every N episodes (default: 10)')
    args = parser.parse_args()

    train(
        n_episodes=args.episodes,
        load=args.load,
        save_every=args.save_every,
        log_every=args.log_every,
    )
