import pytest

from backend.config import LEVELS
from backend.environment import MazeEnvironment


@pytest.mark.parametrize("level_name", list(LEVELS))
def test_maze_has_valid_start_and_goal(level_name):

    env = MazeEnvironment(level_name)

    assert env.agent_position == env.start
    assert env.start != env.goal


def test_invalid_action():

    env = MazeEnvironment(next(iter(LEVELS)))

    with pytest.raises(ValueError):
        env.step(99)


def test_reset():

    env = MazeEnvironment(next(iter(LEVELS)))

    env.step(3)

    assert env.reset() == env.start