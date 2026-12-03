
import asyncio
from pathlib import Path
from threading import RLock

from fastapi import (
    FastAPI,
    HTTPException,
    WebSocket,
    WebSocketDisconnect
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (
    LEVELS,
    DEFAULT_EPISODES,
    MAX_STEPS_PER_EPISODE,
    EVALUATION_EPISODES
)

from .environment import MazeEnvironment
from .agent import QLearningAgent
from .trainer import Trainer


app = FastAPI(title="Maze Runner API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

lock = RLock()

current_level = next(iter(LEVELS))

environment = None
agent = None
trainer = None

training_active = False


def initialize_level(level_name):

    global current_level
    global environment
    global agent
    global trainer

    if level_name not in LEVELS:
        raise ValueError("Unknown maze level")

    current_level = level_name

    environment = MazeEnvironment(level_name)

    agent = QLearningAgent(
        environment.rows,
        environment.cols
    )

    trainer = Trainer(environment, agent)

    return get_state()


def get_state():

    return {
        "level": current_level,
        "maze": environment.maze,
        "rows": environment.rows,
        "cols": environment.cols,
        "start": list(environment.start),
        "goal": list(environment.goal),
        "agent_position": list(environment.agent_position),
        "epsilon": round(agent.epsilon, 4),
        "episodes_trained": len(trainer.history),
        "history": trainer.history
    }


def ensure_not_training():

    if training_active:
        raise HTTPException(
            status_code=409,
            detail="Training is currently active."
        )


class LevelRequest(BaseModel):
    level: str


class TrainRequest(BaseModel):

    episodes: int = Field(
        default=DEFAULT_EPISODES,
        ge=1,
        le=10000
    )

    alpha: float = Field(
        default=0.25,
        gt=0,
        le=1
    )

    gamma: float = Field(
        default=0.92,
        ge=0,
        le=1
    )


@app.on_event("startup")
def startup():
    initialize_level(current_level)


@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "message": "Maze Runner API is running"
    }


@app.get("/api/levels")
def get_levels():

    return {
        "levels": [
            {
                "name": name,
                "rows": len(maze),
                "cols": len(maze[0])
            }
            for name, maze in LEVELS.items()
        ]
    }


@app.get("/api/state")
def state():

    with lock:
        return get_state()


@app.post("/api/level")
def change_level(request: LevelRequest):

    global training_active

    with lock:

        ensure_not_training()

        try:
            return initialize_level(request.level)

        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error)
            )


@app.post("/api/reset")
def reset():

    with lock:

        ensure_not_training()

        initialize_level(current_level)

        return get_state()


@app.post("/api/train")
def train(request: TrainRequest):

    global training_active

    with lock:

        ensure_not_training()
        training_active = True

        try:
            agent.alpha = request.alpha
            agent.gamma = request.gamma

            trainer.train(
                episodes=request.episodes
            )

            evaluation = trainer.evaluate(
                episodes=EVALUATION_EPISODES
            )

            return {
                **get_state(),
                "evaluation": evaluation
            }

        finally:
            training_active = False


@app.post("/api/run")
def run_agent():

    with lock:

        ensure_not_training()

        state = environment.reset()

        path = [list(state)]

        total_reward = 0
        success = False
        seen = {state}

        for _ in range(MAX_STEPS_PER_EPISODE):

            action = agent.get_best_action(state)

            next_state, reward, done = (
                environment.step(action)
            )

            total_reward += reward

            if next_state != state:
                path.append(list(next_state))

            state = next_state

            if done:
                success = True
                break

            if state in seen:
                break

            seen.add(state)

        environment.agent_position = state

        return {
            "path": path,
            "success": success,
            "steps": len(path) - 1,
            "total_reward": total_reward,
            "evaluation": trainer.evaluate(
                episodes=EVALUATION_EPISODES
            )
        }


@app.websocket("/ws/train")
async def live_training(websocket: WebSocket):

    global training_active

    await websocket.accept()

    control = {
        "paused": False,
        "stopped": False
    }

    receiver_task = None

    try:

        # Frontend sends training settings first
        settings = await websocket.receive_json()

        request = TrainRequest(**settings)

        with lock:

            if training_active:
                await websocket.send_json({
                    "type": "error",
                    "message": "Another training session is already active."
                })
                await websocket.close()
                return

            training_active = True

            agent.alpha = request.alpha
            agent.gamma = request.gamma

            trainer.history = []

        async def receive_controls():

            try:
                while True:

                    message = await websocket.receive_json()

                    command = message.get("command")

                    if command == "pause":
                        control["paused"] = True

                    elif command == "resume":
                        control["paused"] = False

                    elif command == "stop":
                        control["stopped"] = True
                        control["paused"] = False

            except WebSocketDisconnect:
                control["stopped"] = True
                control["paused"] = False

        receiver_task = asyncio.create_task(
            receive_controls()
        )

        delay = float(settings.get("speed", 0.04))
        delay = max(0.005, min(delay, 1.0))

        for episode in range(1, request.episodes + 1):

            if control["stopped"]:
                break

            episode_steps = 0

            async def send_step(step_data):

                nonlocal episode_steps

                episode_steps = step_data["step"]

                await websocket.send_json({
                    "type": "step",
                    "episode": episode,
                    "total_episodes": request.episodes,
                    "position": step_data["position"],
                    "step": step_data["step"],
                    "reward": step_data["reward"],
                    "total_reward": step_data["total_reward"],
                    "epsilon": round(agent.epsilon, 4),
                    "action": step_data["action"],
                    "success": step_data["success"]
                })

            result = await trainer.run_episode_live(
                on_step=send_step,
                control=control,
                delay=delay
            )

            if control["stopped"]:
                break

            agent.decay_exploration()

            record = {
                "episode": episode,
                "reward": result["reward"],
                "steps": result["steps"],
                "success": result["success"],
                "epsilon": agent.epsilon
            }

            trainer.history.append(record)

            await websocket.send_json({
                "type": "episode",
                "record": record,
                "history": trainer.history,
                "episodes_completed": episode,
                "total_episodes": request.episodes,
                "epsilon": round(agent.epsilon, 4)
            })

        evaluation = trainer.evaluate(
            episodes=EVALUATION_EPISODES
        )

        await websocket.send_json({
            "type": "complete",
            "stopped": control["stopped"],
            "state": get_state(),
            "evaluation": evaluation
        })

        await websocket.close()

    except WebSocketDisconnect:
        pass

    except Exception as error:

        try:
            await websocket.send_json({
                "type": "error",
                "message": str(error)
            })
        except Exception:
            pass

    finally:

        control["stopped"] = True

        if receiver_task:
            receiver_task.cancel()

        with lock:
            training_active = False


# Serve frontend through FastAPI

FRONTEND_DIR = (
    Path(__file__).resolve().parent.parent / "frontend"
)

if FRONTEND_DIR.exists():

    app.mount(
        "/",
        StaticFiles(
            directory=str(FRONTEND_DIR),
            html=True
        ),
        name="frontend"
    )
