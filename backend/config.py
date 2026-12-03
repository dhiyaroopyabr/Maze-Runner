
# ==========================================================
# MAZE RUNNER - CONFIGURATION
# ==========================================================

LEVELS = {
    "Level 1 - Open Maze": [
        ["S", ".", ".", ".", "."],
        [".", ".", ".", ".", "."],
        [".", ".", ".", ".", "."],
        [".", ".", ".", ".", "."],
        [".", ".", ".", ".", "G"]
    ],

    "Level 2 - Obstacle Maze": [
        ["S", ".", ".", "#", "."],
        [".", "#", ".", "#", "."],
        [".", "#", ".", ".", "."],
        [".", ".", "#", "#", "."],
        ["#", ".", ".", ".", "G"]
    ],

    "Level 3 - Complex Maze": [
        ["S", ".", "#", ".", ".", ".", "."],
        ["#", ".", "#", ".", "#", "#", "."],
        [".", ".", ".", ".", ".", "#", "."],
        [".", "#", "#", "#", ".", "#", "."],
        [".", ".", ".", "#", ".", ".", "."],
        ["#", "#", ".", ".", "#", "#", "."],
        [".", ".", ".", "#", ".", ".", "G"]
    ]
}

# Action space: (row movement, column movement)

ACTIONS = {
    0: (-1, 0),  # UP
    1: (1, 0),   # DOWN
    2: (0, -1),  # LEFT
    3: (0, 1)    # RIGHT
}

ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT"
}

# Reward system

REWARDS = {
    "goal": 100,
    "obstacle": -10,
    "boundary": -5,
    "step": -1
}

# Q-learning parameters

LEARNING_RATE = 0.25
DISCOUNT_FACTOR = 0.92

INITIAL_EPSILON = 1.0
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05

# Training parameters

DEFAULT_EPISODES = 500
MAX_STEPS_PER_EPISODE = 150
EVALUATION_EPISODES = 50
