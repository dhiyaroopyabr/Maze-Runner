
"""
MAZE RUNNER - SAVED MODEL VISUALIZATION

Loads the backend's trained Q-table and generates:
1. Learned maze path
2. Reward per episode
3. Steps per episode
4. Learned policy
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from backend.config import (
    LEVELS,
    ACTIONS,
    MAX_STEPS_PER_EPISODE,
    EVALUATION_EPISODES
)

from backend.environment import MazeEnvironment
from backend.agent import QLearningAgent
from backend.trainer import Trainer


# --------------------------------------------------
# CHECKPOINT PATH
# --------------------------------------------------

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "backend"
    / "models"
)


def checkpoint_path(level_name):

    level_number = list(LEVELS.keys()).index(level_name) + 1

    return MODEL_DIR / f"level_{level_number}.npz"


# --------------------------------------------------
# LOAD SAVED AGENT
# --------------------------------------------------

def load_agent(level_name):

    environment = MazeEnvironment(level_name)

    agent = QLearningAgent(
        rows=environment.rows,
        cols=environment.cols
    )

    path = checkpoint_path(level_name)

    if not path.exists():

        raise FileNotFoundError(
            f"No trained checkpoint found for {level_name}.\n"
            f"Train this level through the frontend first.\n"
            f"Expected checkpoint: {path}"
        )

    history = agent.load(
        path,
        expected_level=level_name
    )

    if not history:

        raise ValueError(
            "The checkpoint has no training history. "
            "Train the selected level before visualizing it."
        )

    print("\nMODEL LOADED")
    print("------------------------------")
    print(f"Level: {level_name}")
    print(f"Checkpoint: {path}")
    print(f"Training episodes: {len(history)}")
    print(f"Alpha: {agent.alpha}")
    print(f"Gamma: {agent.gamma}")
    print(f"Epsilon: {agent.epsilon:.4f}")

    return environment, agent, history


# --------------------------------------------------
# CALCULATE LEARNED PATH
# --------------------------------------------------

def get_learned_path(environment, agent):

    state = environment.reset()

    path = [state]
    visited = {state}

    for _ in range(MAX_STEPS_PER_EPISODE):

        action = agent.get_best_action(state)

        next_state, reward, done = environment.step(action)

        if next_state != state:
            path.append(next_state)

        state = next_state

        if done:
            return path, True

        if state in visited:
            break

        visited.add(state)

    return path, False


# --------------------------------------------------
# MOVING AVERAGE
# --------------------------------------------------

def calculate_moving_average(values, window=20):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return values

    window = min(window, len(values))

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


# --------------------------------------------------
# PLOT MAZE
# --------------------------------------------------

def plot_maze(ax, level_name, path):

    maze = LEVELS[level_name]

    rows = len(maze)
    cols = len(maze[0])

    display_grid = np.zeros((rows, cols))

    for row in range(rows):
        for col in range(cols):

            if maze[row][col] == "#":
                display_grid[row, col] = 1

    ax.imshow(
        display_grid,
        cmap="binary",
        origin="upper",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(np.arange(-0.5, cols, 1))
    ax.set_yticks(np.arange(-0.5, rows, 1))
    ax.grid(color="gray", linewidth=0.7)

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    start = None
    goal = None

    for row in range(rows):
        for col in range(cols):

            if maze[row][col] == "S":
                start = (row, col)

            elif maze[row][col] == "G":
                goal = (row, col)

    ax.text(
        start[1],
        start[0],
        "S",
        ha="center",
        va="center",
        color="green",
        fontsize=13,
        fontweight="bold"
    )

    ax.text(
        goal[1],
        goal[0],
        "G",
        ha="center",
        va="center",
        color="red",
        fontsize=13,
        fontweight="bold"
    )

    if len(path) > 1:

        path_rows = [position[0] for position in path]
        path_cols = [position[1] for position in path]

        ax.plot(
            path_cols,
            path_rows,
            color="deepskyblue",
            linewidth=2.5,
            marker="o",
            markersize=4,
            label="Learned path"
        )

    ax.set_title(
        f"{level_name}\nLearned Agent Path",
        fontsize=11,
        fontweight="bold"
    )


# --------------------------------------------------
# PLOT REWARDS
# --------------------------------------------------

def plot_rewards(ax, history):

    rewards = [
        item["reward"] for item in history
    ]

    episodes = np.arange(1, len(rewards) + 1)

    ax.plot(
        episodes,
        rewards,
        alpha=0.3,
        linewidth=0.8,
        label="Episode reward"
    )

    moving_average = calculate_moving_average(rewards)

    window = min(20, len(rewards))

    if len(moving_average) > 0:

        ma_episodes = np.arange(
            window,
            len(rewards) + 1
        )

        ax.plot(
            ma_episodes,
            moving_average,
            linewidth=2,
            label=f"{window}-episode moving average"
        )

    ax.set_title(
        "Reward per Episode",
        fontweight="bold"
    )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")

    ax.legend()
    ax.grid(alpha=0.25)


# --------------------------------------------------
# PLOT STEPS
# --------------------------------------------------

def plot_steps(ax, history):

    steps = [
        item["steps"] for item in history
    ]

    episodes = np.arange(1, len(steps) + 1)

    ax.plot(
        episodes,
        steps,
        alpha=0.3,
        linewidth=0.8,
        label="Episode steps"
    )

    moving_average = calculate_moving_average(steps)

    window = min(20, len(steps))

    if len(moving_average) > 0:

        ma_episodes = np.arange(
            window,
            len(steps) + 1
        )

        ax.plot(
            ma_episodes,
            moving_average,
            linewidth=2,
            label=f"{window}-episode moving average"
        )

    ax.set_title(
        "Steps per Episode",
        fontweight="bold"
    )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Number of Steps")

    ax.legend()
    ax.grid(alpha=0.25)


# --------------------------------------------------
# PLOT LEARNED POLICY
# --------------------------------------------------

def plot_policy(ax, agent, level_name):

    maze = LEVELS[level_name]

    rows = len(maze)
    cols = len(maze[0])

    arrow_directions = {
        0: (0, -0.30),
        1: (0, 0.30),
        2: (-0.30, 0),
        3: (0.30, 0)
    }

    for row in range(rows):
        for col in range(cols):

            cell = maze[row][col]

            if cell == "#":
                continue

            if cell == "S":
                ax.text(
                    col, row, "S",
                    ha="center",
                    va="center",
                    color="green",
                    fontweight="bold"
                )
                continue

            if cell == "G":
                ax.text(
                    col, row, "G",
                    ha="center",
                    va="center",
                    color="red",
                    fontweight="bold"
                )
                continue

            q_values = agent.q_table[row, col]

            if np.allclose(q_values, 0):
                continue

            action = agent.get_best_action((row, col))

            dx, dy = arrow_directions[action]

            ax.arrow(
                col - dx * 0.5,
                row - dy * 0.5,
                dx,
                dy,
                head_width=0.12,
                head_length=0.12,
                fc="dodgerblue",
                ec="dodgerblue",
                length_includes_head=True
            )

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)

    ax.set_xticks(np.arange(-0.5, cols, 1))
    ax.set_yticks(np.arange(-0.5, rows, 1))

    ax.grid(color="gray", linewidth=0.7)

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    ax.set_title(
        "Learned Policy",
        fontweight="bold"
    )


# --------------------------------------------------
# MAIN VISUALIZATION
# --------------------------------------------------

def visualize(level_name, save_dir):

    environment, agent, history = load_agent(level_name)

    path, reached_goal = get_learned_path(
        environment,
        agent
    )

    # Evaluate the loaded model without training it.
    trainer = Trainer(environment, agent)

    evaluation = trainer.evaluate(
        episodes=EVALUATION_EPISODES
    )

    print("\nLEARNED PATH")
    print("------------------------------")
    print(f"Path length: {len(path) - 1} moves")
    print(f"Reached goal: {'Yes' if reached_goal else 'No'}")

    if reached_goal:
        print(f"Path: {path}")

    print("\nMODEL EVALUATION")
    print("------------------------------")
    print(f"Success rate: {evaluation['success_rate']}%")
    print(f"Average reward: {evaluation['average_reward']}")
    print(f"Average steps: {evaluation['average_steps']}")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    fig.suptitle(
        "MAZE RUNNER - REINFORCEMENT LEARNING STUDIO",
        fontsize=16,
        fontweight="bold"
    )

    plot_maze(
        axes[0, 0],
        level_name,
        path
    )

    plot_rewards(
        axes[0, 1],
        history
    )

    plot_steps(
        axes[1, 0],
        history
    )

    plot_policy(
        axes[1, 1],
        agent,
        level_name
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    save_dir = Path(save_dir)
    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    level_number = list(LEVELS.keys()).index(level_name) + 1

    output_path = (
        save_dir
        / f"level_{level_number}_visualization.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nVISUALIZATION SAVED")
    print("------------------------------")
    print(output_path.resolve())

    plt.show()


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Visualize a saved Maze Runner Q-learning model"
    )

    parser.add_argument(
        "--level",
        type=str,
        choices=list(LEVELS.keys()),
        default="Level 1 - Open Maze"
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="visualization/output"
    )

    args = parser.parse_args()

    visualize(
        level_name=args.level,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()
