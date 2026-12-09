# -*- coding: utf-8 -*-
"""
This project implements a simple GridWorld reinforcement-learning problem in
which an agent learns to reach a goal by interacting with the environment.
Tabular SARSA and Q-learning are compared to illustrate exploration,
temporal-difference learning, and the difference between on-policy and
off-policy control.

Created on Mon Jul 27 15:11:28 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np

class GridWorld:
    """Small deterministic grid-world environment."""

    ACTIONS = np.array([
        [-1, 0],   # up
        [0, 1],    # right
        [1, 0],    # down
        [0, -1],   # left
    ])

    def __init__(
        self,
        rows=4,
        cols=4,
        start=(3, 0),
        goal=(0, 3),
        obstacles=((1, 1),),
    ):
        self.rows = rows
        self.cols = cols
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.obstacles = {tuple(x) for x in obstacles}

        if self.start == self.goal:
            raise ValueError("start and goal must differ")
        if self.start in self.obstacles or self.goal in self.obstacles:
            raise ValueError("start and goal cannot be obstacles")

        self.n_states = rows * cols
        self.n_actions = len(self.ACTIONS)
        self.state = self.start

    def _index(self, position):
        row, col = position
        return row * self.cols + col

    def _position(self, state):
        return divmod(int(state), self.cols)

    def reset(self):
        self.state = self.start
        return self._index(self.state)

    def step(self, action):
        if not 0 <= action < self.n_actions:
            raise ValueError("invalid action")

        candidate = tuple(np.asarray(self.state) + self.ACTIONS[action])
        row, col = candidate

        valid = (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and candidate not in self.obstacles
        )
        if valid:
            self.state = candidate

        done = self.state == self.goal
        reward = 10.0 if done else -1.0
        return self._index(self.state), reward, done



def epsilon_greedy(Q, state, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))

    values = Q[state]
    best_actions = np.flatnonzero(
        np.isclose(values, np.max(values))
    )
    return int(rng.choice(best_actions))


def train_control(
    env,
    method="q_learning",
    episodes=1000,
    alpha=0.2,
    gamma=0.95,
    epsilon=0.3,
    epsilon_min=0.02,
    epsilon_decay=0.995,
    max_steps=200,
    seed=1,
):
    """Train a tabular SARSA or Q-learning agent."""

    if method not in {"sarsa", "q_learning"}:
        raise ValueError("method must be 'sarsa' or 'q_learning'")

    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    episode_returns = np.zeros(episodes)

    for episode in range(episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon, rng)

        for _ in range(max_steps):
            next_state, reward, done = env.step(action)
            episode_returns[episode] += reward

            if done:
                target = reward
            elif method == "sarsa":
                next_action = epsilon_greedy(Q, next_state, epsilon, rng)
                target = reward + gamma * Q[next_state, next_action]
            else:
                target = reward + gamma * np.max(Q[next_state])

            Q[state, action] += alpha * (target - Q[state, action])

            if done:
                break

            state = next_state
            if method == "sarsa":
                action = next_action
            else:
                action = epsilon_greedy(Q, state, epsilon, rng)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    return Q, episode_returns


def greedy_path(env, Q, max_steps=50):
    """Return positions visited by the greedy policy."""

    state = env.reset()
    path = [env._position(state)]

    for _ in range(max_steps):
        action = int(np.argmax(Q[state]))
        state, _, done = env.step(action)
        path.append(env._position(state))
        if done:
            return path

    raise RuntimeError("the greedy policy did not reach the goal")



# %% Comparison

env = GridWorld()

Q_sarsa, returns_sarsa = train_control(
    env,
    method="sarsa",
    seed=1,
)

Q_q, returns_q = train_control(
    env,
    method="q_learning",
    seed=1,
)

print("SARSA path:", greedy_path(env, Q_sarsa))
print("Q-learning path:", greedy_path(env, Q_q))

print(
    "Mean final SARSA return:",
    np.mean(returns_sarsa[-100:])
)
print(
    "Mean final Q-learning return:",
    np.mean(returns_q[-100:])
)
