import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class LinearQNet(nn.Module):
    def __init__(self, input_size=11, hidden_size=256, output_size=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.net(x)

    def save(self, path='model.pth'):
        torch.save(self.state_dict(), path)
        print(f'Model saved → {path}')

    def load(self, path='model.pth'):
        if os.path.exists(path):
            self.load_state_dict(torch.load(path, map_location=DEVICE))
            print(f'Model loaded ← {path}')
        else:
            print(f'No saved model found at {path}, starting fresh.')


class QTrainer:
    def __init__(self, model, lr=1e-3, gamma=0.9):
        self.model = model
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=lr)

    def train_step(self, states, actions, rewards, next_states, dones):
        states      = torch.tensor(states,      dtype=torch.float32).to(DEVICE)
        actions     = torch.tensor(actions,     dtype=torch.long).to(DEVICE)
        rewards     = torch.tensor(rewards,     dtype=torch.float32).to(DEVICE)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(DEVICE)
        dones       = torch.tensor(dones,       dtype=torch.bool).to(DEVICE)

        # Add batch dim if single sample
        if states.dim() == 1:
            states      = states.unsqueeze(0)
            actions     = actions.unsqueeze(0)
            rewards     = rewards.unsqueeze(0)
            next_states = next_states.unsqueeze(0)
            dones       = dones.unsqueeze(0)

        # Q values for current states
        q_pred = self.model(states)

        # Bellman target
        with torch.no_grad():
            q_next = self.model(next_states)
            q_target = q_pred.clone()
            for i in range(len(dones)):
                new_q = rewards[i]
                if not dones[i]:
                    new_q = rewards[i] + self.gamma * torch.max(q_next[i])
                q_target[i][actions[i]] = new_q

        self.optimizer.zero_grad()
        loss = F.mse_loss(q_pred, q_target)
        loss.backward()
        self.optimizer.step()

        return loss.item()
