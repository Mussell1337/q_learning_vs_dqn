# Reinforcement Learning Control: Tabular Q-Learning vs. Deep Q-Network (DQN)

## Overview
This project implements and compares two foundational Reinforcement Learning (RL) algorithms—**Tabular Q-Learning** and **Deep Q-Network (DQN)**—on the classic **CartPole-v1 (Inverted Pendulum on a Movable Cart)** control problem using Python, Gymnasium, NumPy, and PyTorch.

The objective of the controller is to keep an unstable inverted pendulum balanced upright ($\theta \approx 0^\circ$) on a horizontally moving cart for as long as possible (up to the maximum episode limit of **500 steps**).

---

## Problem Formulation (`CartPole-v1`)
* **State Space ($s_t$):** 4 continuous physical variables:
  1. Cart Position ($x \in [-2.4, 2.4]\text{ m}$)
  2. Cart Velocity ($\dot{x}$)
  3. Pole Angle ($\theta \in [-12^\circ, 12^\circ]$ or $[-0.21, 0.21]\text{ rad}$)
  4. Pole Angular Velocity ($\dot{\theta}$)
* **Action Space ($a_t$):** 2 discrete control inputs:
  * `0`: Push cart Left
  * `1`: Push cart Right
* **Reward Function ($r_t$):** `+1.0` for every time step the pole remains upright within track boundaries.
* **Termination Condition:** The episode ends (`done = True`) if $|\theta| > 12^\circ$, $|x| > 2.4\text{ m}$, or `500` time steps are reached.

---

## Algorithms Implemented

### 1. Tabular Q-Learning (`TabularQLearningAgent`)
* **State Discretization:** Continuous sensor values are quantized into discrete buckets using `bins = (3, 3, 6, 6)`, creating $3 \times 3 \times 6 \times 6 = 324$ discrete states and a lookup table of shape `(3, 3, 6, 6, 2)` (`648` Q-values).
* **Action Selection:** $\epsilon$-greedy exploration decaying from $\epsilon = 1.0$ to $\epsilon_{\min} = 0.05$ (`decay = 0.992`).
* **Update Rule (Bellman Equation):**
  $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \Big]$$
  with learning rate $\alpha = 0.15$ and discount factor $\gamma = 0.99$.

### 2. Deep Q-Network (`QNetwork` & `DQNAgent`)
* **Continuous State Input:** Feeds the raw 4D continuous state vector $[x, \dot{x}, \theta, \dot{\theta}]$ directly into a Multi-Layer Perceptron (`4 -> 64 -> 64 -> 2` with `ReLU` activations) without discretization.
* **Experience Replay Buffer:** Stores up to `10,000` past transitions $(s_t, a_t, r_t, s_{t+1}, \text{done})$ and trains on random minibatches of size `64` to break temporal correlation.
* **Target Network Stabilization:** Uses a separate frozen Target Network to compute Bellman targets:
  $$y_t = r_t + \gamma \max_{a'} Q_{\text{target}}(s_{t+1}, a'; \theta^-)$$
  Weights are synchronized from the Online Network every `10` episodes, minimizing Mean Squared Error (MSE) loss via the `Adam` optimizer (`lr = 0.001`).

---

## Installation & Usage

### Prerequisites
Install the required Python packages:
```bash
pip install gymnasium torch numpy matplotlib
```

### Running the Experiment
Execute the main script to train both agents for `500` episodes, run a `20`-episode greedy evaluation ($\epsilon = 0$), and plot the learning curves:
```bash
python q_learning_vs_dqn.py
```

---

## Comparison of Results

| Criterion | Tabular Q-Learning | Deep Q-Network (DQN) |
| :--- | :--- | :--- |
| **State Representation** | Discretized grid (`3 × 3 × 6 × 6` bins) | Raw 4D continuous floats |
| **Q-Value Storage** | Lookup array (`324 × 2` entries) | Neural network parameters (`4 → 64 → 64 → 2`) |
| **Training Speed (500 eps)** | Fast (~0.5–1 s on CPU) | Slower (~6–12 s on CPU due to backpropagation) |
| **Greedy Evaluation Score** | Moderate (~150–300 steps) | High (~450–500 steps) |
| **Scalability** | Limited by curse of dimensionality | Scales to high-dimensional continuous systems |

### Key Conclusions
1. **Precision vs. Quantization:** Tabular Q-Learning converges quickly on a small discretized state space, but coarse binning around $\theta = 0^\circ$ causes oscillation and early failure.
2. **Generalization:** DQN preserves continuous state precision and generalizes across nearby states through neural network approximation, achieving consistently higher balance durations.
3. **Stability Mechanisms:** Experience Replay and periodic Target Network updates prevent divergence during neural network training.

---

## Quick Parameter Customization
* **Adjust Q-Table resolution:** Modify `bins=(3, 3, 6, 6)` in `TabularQLearningAgent.__init__()`.
* **Adjust DQN network width or learning rate:** Modify hidden layer sizes (`64`) in `QNetwork` or `lr=0.001` in `DQNAgent`.
* **Enable live physics rendering:** Pass `render_mode="human"` to `gym.make("CartPole-v1", render_mode="human")` inside `evaluate_agent()`.