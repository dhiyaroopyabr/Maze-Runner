
import numpy as np

from .config import (
    LEARNING_RATE,
    DISCOUNT_FACTOR,
    INITIAL_EPSILON,
    EPSILON_DECAY,
    MIN_EPSILON
)


class QLearningAgent:

    def __init__(
        self,
        rows,
        cols,
        n_actions=4,
        alpha=LEARNING_RATE,
        gamma=DISCOUNT_FACTOR,
        epsilon=INITIAL_EPSILON,
        epsilon_decay=EPSILON_DECAY,
        min_epsilon=MIN_EPSILON
    ):

        self.rows = rows
        self.cols = cols
        self.n_actions = n_actions

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.initial_epsilon = epsilon

        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        self.q_table = np.zeros(
            (rows, cols, n_actions),
            dtype=np.float64
        )

    def choose_action(self, state, explore=True):

        # Exploration

        if explore and np.random.random() < self.epsilon:
            return int(np.random.randint(self.n_actions))

        # Exploitation

        row, col = state

        q_values = self.q_table[row, col]

        best_actions = np.flatnonzero(
            np.isclose(q_values, q_values.max())
        )

        return int(np.random.choice(best_actions))

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        row, col = state
        next_row, next_col = next_state

        current_q = self.q_table[row, col, action]

        if done:
            future_q = 0

        else:
            future_q = np.max(
                self.q_table[next_row, next_col]
            )

        target = reward + self.gamma * future_q

        self.q_table[row, col, action] += (
            self.alpha * (target - current_q)
        )

    def decay_exploration(self):

        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay
        )

    def get_best_action(self, state):

        return self.choose_action(
            state,
            explore=False
        )

    def reset(self):

        self.q_table.fill(0)

        self.epsilon = self.initial_epsilon
