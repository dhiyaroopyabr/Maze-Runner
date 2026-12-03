
from copy import deepcopy

from .config import LEVELS, ACTIONS, REWARDS


class MazeEnvironment:

    def __init__(self, level_name):

        if level_name not in LEVELS:
            raise ValueError("Invalid maze level")

        self.level_name = level_name
        self.maze = deepcopy(LEVELS[level_name])

        self.rows = len(self.maze)
        self.cols = len(self.maze[0])

        if any(len(row) != self.cols for row in self.maze):
            raise ValueError("Maze rows must have equal lengths")

        starts = []
        goals = []

        for row in range(self.rows):
            for col in range(self.cols):

                if self.maze[row][col] == "S":
                    starts.append((row, col))

                elif self.maze[row][col] == "G":
                    goals.append((row, col))

        if len(starts) != 1 or len(goals) != 1:
            raise ValueError(
                "Maze must contain exactly one S and one G"
            )

        self.start = starts[0]
        self.goal = goals[0]

        self.reset()

    def reset(self):

        self.agent_position = self.start
        self.done = False

        return self.agent_position

    def step(self, action):

        if self.done:
            raise RuntimeError("Episode already finished")

        if action not in ACTIONS:
            raise ValueError("Invalid action")

        row, col = self.agent_position

        move_row, move_col = ACTIONS[action]

        new_row = row + move_row
        new_col = col + move_col

        # Boundary check

        if not (
            0 <= new_row < self.rows
            and 0 <= new_col < self.cols
        ):
            return (
                self.agent_position,
                REWARDS["boundary"],
                False
            )

        # Obstacle check

        if self.maze[new_row][new_col] == "#":
            return (
                self.agent_position,
                REWARDS["obstacle"],
                False
            )

        # Update agent position

        self.agent_position = (new_row, new_col)

        # Goal check

        if self.agent_position == self.goal:

            self.done = True

            return (
                self.agent_position,
                REWARDS["goal"],
                True
            )

        return (
            self.agent_position,
            REWARDS["step"],
            False
        )
