
import json
import os
from pathlib import Path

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

        if explore and np.random.random() < self.epsilon:
            return int(np.random.randint(self.n_actions))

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

    # --------------------------------------------------
    # SAVE Q-TABLE AND TRAINING METADATA
    # --------------------------------------------------

    def save(
        self,
        file_path,
        history=None,
        level_name=None
    ):

        file_path = Path(file_path)
        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        history_json = json.dumps(
            history if history is not None else []
        )

        temp_path = file_path.with_suffix(
            file_path.suffix + ".tmp"
        )

        try:
            with open(temp_path, "wb") as file:

                np.savez_compressed(
                    file,
                    q_table=self.q_table,
                    rows=self.rows,
                    cols=self.cols,
                    n_actions=self.n_actions,
                    alpha=self.alpha,
                    gamma=self.gamma,
                    epsilon=self.epsilon,
                    initial_epsilon=self.initial_epsilon,
                    epsilon_decay=self.epsilon_decay,
                    min_epsilon=self.min_epsilon,
                    level_name=level_name or "",
                    history_json=history_json
                )

            # Replace the old checkpoint atomically.
            os.replace(temp_path, file_path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

    # --------------------------------------------------
    # LOAD Q-TABLE AND TRAINING METADATA
    # --------------------------------------------------

    def load(
        self,
        file_path,
        expected_level=None
    ):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {file_path}"
            )

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

            saved_q_table = data["q_table"]

            if saved_q_table.shape != self.q_table.shape:
                raise ValueError(
                    "Checkpoint dimensions do not match "
                    "the selected maze."
                )

            saved_level = str(
                data["level_name"].item()
            )

            if (
                expected_level is not None
                and saved_level != expected_level
            ):
                raise ValueError(
                    "Checkpoint belongs to a different maze level."
                )

            if not np.all(np.isfinite(saved_q_table)):
                raise ValueError(
                    "Checkpoint contains invalid Q-values."
                )

            history = json.loads(
                str(data["history_json"].item())
            )

            self.q_table = saved_q_table.copy()

            self.alpha = float(data["alpha"].item())
            self.gamma = float(data["gamma"].item())

            self.epsilon = float(data["epsilon"].item())
            self.initial_epsilon = float(
                data["initial_epsilon"].item()
            )

            self.epsilon_decay = float(
                data["epsilon_decay"].item()
            )

            self.min_epsilon = float(
                data["min_epsilon"].item()
            )

        return history
