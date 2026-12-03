
import asyncio

from .config import (
    DEFAULT_EPISODES,
    MAX_STEPS_PER_EPISODE,
    EVALUATION_EPISODES
)


class Trainer:

    def __init__(
        self,
        environment,
        agent,
        max_steps=MAX_STEPS_PER_EPISODE
    ):
        self.environment = environment
        self.agent = agent
        self.max_steps = max_steps
        self.history = []

    def run_episode(self, training=True):

        state = self.environment.reset()

        total_reward = 0
        steps = 0
        success = False

        while steps < self.max_steps:

            action = self.agent.choose_action(
                state,
                explore=training
            )

            next_state, reward, done = (
                self.environment.step(action)
            )

            if training:
                self.agent.update(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                success = True
                break

        return {
            "reward": float(total_reward),
            "steps": steps,
            "success": int(success)
        }

    async def run_episode_live(
        self,
        on_step,
        control,
        delay=0.04
    ):

        state = self.environment.reset()

        total_reward = 0
        steps = 0
        success = False

        while steps < self.max_steps:

            # Pause / resume / stop control
            while control["paused"] and not control["stopped"]:
                await asyncio.sleep(0.05)

            if control["stopped"]:
                break

            action = self.agent.choose_action(
                state,
                explore=True
            )

            next_state, reward, done = (
                self.environment.step(action)
            )

            self.agent.update(
                state,
                action,
                reward,
                next_state,
                done
            )

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                success = True

            # Send actual step information to frontend
            await on_step({
                "position": list(state),
                "previous_position": list(self.environment.previous_position)
                if hasattr(self.environment, "previous_position")
                else None,
                "action": action,
                "reward": reward,
                "total_reward": total_reward,
                "step": steps,
                "success": success
            })

            await asyncio.sleep(delay)

            if done:
                break

        return {
            "reward": float(total_reward),
            "steps": steps,
            "success": int(success)
        }

    def train(self, episodes=DEFAULT_EPISODES):

        self.history = []

        for episode in range(1, episodes + 1):

            result = self.run_episode(training=True)

            self.agent.decay_exploration()

            self.history.append({
                "episode": episode,
                "reward": result["reward"],
                "steps": result["steps"],
                "success": result["success"],
                "epsilon": self.agent.epsilon
            })

        return self.history

    def evaluate(self, episodes=EVALUATION_EPISODES):

        if episodes <= 0:
            raise ValueError("Episodes must be positive")

        results = []

        for _ in range(episodes):
            results.append(
                self.run_episode(training=False)
            )

        success_count = sum(
            result["success"] for result in results
        )

        average_reward = sum(
            result["reward"] for result in results
        ) / episodes

        average_steps = sum(
            result["steps"] for result in results
        ) / episodes

        return {
            "episodes": episodes,
            "success_rate": round(
                success_count / episodes * 100, 2
            ),
            "average_reward": round(average_reward, 2),
            "average_steps": round(average_steps, 2)
        }

    def reset(self):
        self.history = []
