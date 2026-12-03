from backend.agent import QLearningAgent
from backend.config import LEVELS
from backend.environment import MazeEnvironment
from backend.trainer import Trainer


def test_training_episode_count():

    env = MazeEnvironment(next(iter(LEVELS)))

    agent = QLearningAgent(
        env.rows,
        env.cols
    )

    trainer = Trainer(env, agent)

    history = trainer.train(episodes=8)

    assert len(history) == 8

    assert history[-1]["episode"] == 8