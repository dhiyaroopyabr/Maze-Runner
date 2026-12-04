
"""
MAZE RUNNER - REINFORCEMENT LEARNING VISUALIZATION

Trains a Q-learning agent and generates a 2x2 visualization:
1. Maze with the learned path
2. Reward per episode
3. Steps per episode
4. Learned policy (directional arrows)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from backend.config import (
    LEVELS,
    ACTIONS,
    ACTION_NAMES,
    DEFAULT_EPISODES,
    MAX_STEPS_PER_EPISODE,
)
from backend.environment import MazeEnvironment
from backend.agent import QLearningAgent
from backend.trainer import Trainer


# --------------------------------------------------
# 1. TRAIN THE AGENT
# --------------------------------------------------

def train_agent(level_name, episodes, alpha, gamma):

    maze = LEVELS[level_name]

    rows = len(maze)
    cols = len(maze[0])

    environment = MazeEnvironment(level_name)

    agent = QLearningAgent(
        rows=rows,
        cols=cols,
        alpha=alpha,
        gamma=gamma
    )

    trainer = Trainer(environment, agent)

    history = trainer.train(episodes)

    successful_episodes = sum(
        item["success"] for item in history
    )

    print("\nTRAINING COMPLETED")
    print("------------------------------")
    print(f"Level: {level_name}")
    print(f"Episodes: {episodes}")
    print(f"Successful episodes: {successful_episodes}")
    print(
        f"Training success percentage: "
        f"{successful_episodes / episodes * 100:.2f}%"
    )
    print(f"Final epsilon: {agent.epsilon:.4f}")

    return environment, agent, history


# --------------------------------------------------
# 2. CALCULATE THE LEARNED PATH
# --------------------------------------------------

def get_learned_path(environment, agent, level_name):

    maze = LEVELS[level_name]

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

        # Prevent the path from getting stuck in a loop.
        if state in visited:
            break

        visited.add(state)

    return path, False


# --------------------------------------------------
# 3. MOVING AVERAGE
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
# 4. DRAW THE MAZE AND LEARNED PATH
# --------------------------------------------------

def plot_maze(ax, level_name, path):

    maze = LEVELS[level_name]

    rows = len(maze)
    cols = len(maze[0])

    display_grid = np.zeros((rows, cols))

    for row in range(rows):
        for col in range(cols):

            cell = maze[row][col]

            if cell == "#":
                display_grid[row, col] = 1

    ax.imshow(
        display_grid,
        cmap="binary",
        origin="upper",
        vmin=0,
        vmax=1
    )

    # Draw grid boundaries.
    ax.set_xticks(np.arange(-0.5, cols, 1))
    ax.set_yticks(np.arange(-0.5, rows, 1))
    ax.grid(color="gray", linewidth=0.7)

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    # Mark start and goal.
    start = None
    goal = None

    for r in range(rows):
        for c in range(cols):

            if maze[r][c] == "S":
                start = (r, c)

            elif maze[r][c] == "G":
                goal = (r, c)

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

    # Draw the learned path.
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
# 5. REWARD GRAPH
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

    if len(moving_average) > 0:

        ma_episodes = np.arange(
            len(moving_average),
            len(moving_average) + 1
        )

        # Correct x-axis positions for the moving average.
        ma_episodes = np.arange(
            len(moving_average)
        ) + min(20, len(rewards))

        ax.plot(
            ma_episodes,
            moving_average,
            linewidth=2,
            label="Moving average"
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
# 6. STEPS GRAPH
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

    if len(moving_average) > 0:

        ma_episodes = np.arange(
            len(moving_average)
        ) + min(20, len(steps))

        ax.plot(
            ma_episodes,
            moving_average,
            linewidth=2,
            label="Moving average"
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
# 7. LEARNED POLICY
# --------------------------------------------------

def plot_policy(ax, agent, level_name):

    maze = LEVELS[level_name]

    rows = len(maze)
    cols = len(maze[0])

    # Arrow directions in Matplotlib coordinates.
    arrow_directions = {
        0: (0, -0.30),    # UP
        1: (0, 0.30),     # DOWN
        2: (-0.30, 0),    # LEFT
        3: (0.30, 0)      # RIGHT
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

            # Do not display arbitrary actions for unexplored cells.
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
# 8. MAIN VISUALIZATION
# --------------------------------------------------

def visualize(level_name, episodes, alpha, gamma, save_dir):

    environment, agent, history = train_agent(
        level_name,
        episodes,
        alpha,
        gamma
    )

    path, reached_goal = get_learned_path(
        environment,
        agent,
        level_name
    )

    print("\nLEARNED PATH")
    print("------------------------------")
    print(f"Path length: {len(path) - 1} moves")
    print(f"Reached goal: {'Yes' if reached_goal else 'No'}")

    if reached_goal:
        print(f"Path: {path}")

    # Create dashboard.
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

    # Save visualization.
    save_dir = Path(save_dir)
    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        level_name.lower()
        .replace(" ", "_")
        .replace("-", "")
        + "_visualization.png"
    )

    output_path = save_dir / filename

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
# 9. COMMAND LINE ARGUMENTS
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Maze Runner Q-learning visualization"
    )

    parser.add_argument(
        "--level",
        type=str,
        choices=list(LEVELS.keys()),
        default="Level 1 - Open Maze"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.92
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="visualization/output"
    )

    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("Episodes must be greater than zero.")

    if not 0 < args.alpha <= 1:
        parser.error("Alpha must be greater than 0 and at most 1.")

    if not 0 <= args.gamma <= 1:
        parser.error("Gamma must be between 0 and 1.")

    visualize(
        level_name=args.level,
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()
