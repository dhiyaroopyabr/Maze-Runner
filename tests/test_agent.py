from backend.agent import QLearningAgent


def test_q_table_shape():

    agent = QLearningAgent(5, 5)

    assert agent.q_table.shape == (5, 5, 4)


def test_q_value_update():

    agent = QLearningAgent(
        rows=2,
        cols=2,
        alpha=1.0,
        gamma=0.0
    )

    agent.update(
        (0, 0),
        3,
        5,
        (0, 1),
        False
    )

    assert agent.q_table[0, 0, 3] == 5