import random
from collections import deque

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# 1. TABULAR Q-LEARNING AGENT (Requires Discretizing Continuous States)
class TabularQLearningAgent:
    def __init__(self, bins=(3, 3, 6, 6), n_actions=2, alpha=0.15, gamma=0.99):
        self.bins = bins
        self.n_actions = n_actions
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor

        # Create bin edges for [x, x_dot, theta, theta_dot]
        self.state_bins = [
            np.linspace(-2.4, 2.4, bins[0] - 1),
            np.linspace(-3.0, 3.0, bins[1] - 1),
            np.linspace(-0.21, 0.21, bins[2] - 1),  # +-12 deg in radians
            np.linspace(-3.5, 3.5, bins[3] - 1),
        ]

        # Q-table shape: (3, 3, 6, 6, 2) -> 324 states x 2 actions = 648 values
        self.q_table = np.zeros(bins + (n_actions,))

    def discretize(self, obs):
        """Convert 4 continuous floats into discrete bin indices."""
        return tuple(
            int(np.digitize(obs[i], self.state_bins[i])) for i in range(len(obs))
        )

    def select_action(self, state_idx, epsilon):
        """Epsilon-greedy policy (Slide 7 & 66)."""
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)  # Explore
        return int(np.argmax(self.q_table[state_idx]))  # Exploit

    def update(self, state_idx, action, reward, next_state_idx, done):
        """Bellman update equation (Slide 16 & 21)."""
        best_next_q = 0.0 if done else np.max(self.q_table[next_state_idx])
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[state_idx][action]
        self.q_table[state_idx][action] += self.alpha * td_error


# 2. DEEP Q-NETWORK (DQN) AGENT (Uses Raw Continuous States + Neural Network)

class QNetwork(nn.Module):
    """MLP approximating Q(s, a; theta) (Slide 43 & 65)."""

    def __init__(self, state_dim=4, n_actions=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, state_dim=4, n_actions=2, lr=0.001, gamma=0.99):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = 64
        self.memory = deque(maxlen=10_000)  # Experience Replay Buffer (Slide 48)

        # Online Q-Network and Target Q-Network (Slide 49 & 74)
        self.online_net = QNetwork(state_dim, n_actions)
        self.target_net = QNetwork(state_dim, n_actions)
        self.target_net.load_state_dict(self.online_net.state_dict())

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def select_action(self, state, epsilon):
        """Epsilon-greedy action selection."""
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            return int(self.online_net(state_t).argmax().item())

    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self):
        """Sample random minibatch and minimize MSE loss (Slide 59-60)."""
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.LongTensor(actions).unsqueeze(1)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(np.array(next_states))
        dones_t = torch.FloatTensor(dones)

        # Predicted Q(s, a) from Online Network
        predicted_q = self.online_net(states_t).gather(1, actions_t).squeeze(1)

        # Target y = r + gamma * max_a' Q_target(s', a') (0 if terminal)
        with torch.no_grad():
            max_next_q = self.target_net(next_states_t).max(1)[0]
            target_q = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        loss = self.loss_fn(predicted_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def sync_target_network(self):
        """Copy online weights to target network every N episodes (Slide 74)."""
        self.target_net.load_state_dict(self.online_net.state_dict())


# ==============================================================================
# 3. TRAINING & EVALUATION LOOPS
# ==============================================================================
def train_q_learning(episodes=500):
    env = gym.make("CartPole-v1")
    agent = TabularQLearningAgent()
    rewards_history = []
    epsilon = 1.0

    for ep in range(episodes):
        obs, _ = env.reset(seed=SEED + ep)
        state_idx = agent.discretize(obs)
        total_reward = 0

        while True:
            action = agent.select_action(state_idx, epsilon)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state_idx = agent.discretize(next_obs)

            agent.update(state_idx, action, reward, next_state_idx, done)
            state_idx = next_state_idx
            total_reward += reward
            if done:
                break

        epsilon = max(0.05, epsilon * 0.992)
        rewards_history.append(total_reward)

    env.close()
    return agent, rewards_history


def train_dqn(episodes=500):
    env = gym.make("CartPole-v1")
    agent = DQNAgent()
    rewards_history = []
    epsilon = 1.0

    for ep in range(episodes):
        state, _ = env.reset(seed=SEED + ep)
        total_reward = 0

        while True:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, done)
            agent.train_step()

            state = next_state
            total_reward += reward
            if done:
                break

        if (ep + 1) % 10 == 0:  # Sync target net every 10 episodes (Slide 78)
            agent.sync_target_network()

        epsilon = max(0.05, epsilon * 0.992)
        rewards_history.append(total_reward)

    env.close()
    return agent, rewards_history


def evaluate_agent(agent, is_dqn=False, test_episodes=20):
    """Test learned greedy policy (epsilon = 0)."""
    env = gym.make("CartPole-v1")
    scores = []
    for ep in range(test_episodes):
        obs, _ = env.reset(seed=1000 + ep)
        total = 0
        while True:
            if is_dqn:
                action = agent.select_action(obs, epsilon=0.0)
            else:
                action = agent.select_action(agent.discretize(obs), epsilon=0.0)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        scores.append(total)
    env.close()
    return np.mean(scores), np.std(scores)



# 4. RUN COMPARISON & PLOT RESULTS
if __name__ == "__main__":
    EPISODES = 500
    print("Training Tabular Q-Learning...")
    q_agent, q_rewards = train_q_learning(EPISODES)

    print("Training Deep Q-Network (DQN)...")
    dqn_agent, dqn_rewards = train_dqn(EPISODES)

    q_mean, q_std = evaluate_agent(q_agent, is_dqn=False)
    dqn_mean, dqn_std = evaluate_agent(dqn_agent, is_dqn=True)

    print("\n--- Greedy Evaluation (20 Episodes, Max = 500) ---")
    print(f"Tabular Q-Learning : {q_mean:.1f} +- {q_std:.1f}")
    print(f"Deep Q-Network     : {dqn_mean:.1f} +- {dqn_std:.1f}")

    # Moving average helper
    def moving_avg(data, window=30):
        return np.convolve(data, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    axes[0].plot(q_rewards, alpha=0.3, label="Episode Reward")
    axes[0].plot(moving_avg(q_rewards), linewidth=2, label="30-Ep Moving Avg")
    axes[0].set_title("Tabular Q-Learning (Discretized States)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(dqn_rewards, alpha=0.3, color="tab:orange", label="Episode Reward")
    axes[1].plot(moving_avg(dqn_rewards), linewidth=2, color="tab:red", label="30-Ep Moving Avg")
    axes[1].set_title("Deep Q-Network / DQN (Continuous States)")
    axes[1].set_xlabel("Episode")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()