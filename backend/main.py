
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

MODEL_DIR = Path(__file__).resolve().parent / "models"

current_level = next(iter(LEVELS))

environment = None
agent = None
trainer = None

training_active = False


# --------------------------------------------------
# CHECKPOINT MANAGEMENT
# --------------------------------------------------

def checkpoint_path(level_name):

    level_number = list(LEVELS.keys()).index(level_name) + 1

    return MODEL_DIR / f"level_{level_number}.npz"


def save_current_checkpoint():

    if agent is None or trainer is None:
        return

    path = checkpoint_path(current_level)

    agent.save(
        path,
        history=trainer.history,
        level_name=current_level
    )

    print(f"Checkpoint saved: {path}")


def delete_checkpoint(level_name):

    path = checkpoint_path(level_name)

    if path.exists():
        path.unlink()
        print(f"Checkpoint deleted: {path}")


# --------------------------------------------------
# INITIALIZE MAZE LEVEL
# --------------------------------------------------

def initialize_level(
    level_name,
    load_checkpoint=True
):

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

    trainer = Trainer(
        environment,
        agent
    )

    path = checkpoint_path(level_name)

    if load_checkpoint and path.exists():

        try:
            history = agent.load(
                path,
                expected_level=level_name
            )

            trainer.history = history

            print(
                f"Loaded checkpoint for {level_name}"
            )

        except Exception as error:
            raise RuntimeError(
                f"Could not load checkpoint for "
                f"{level_name}: {error}"
            ) from error

    return get_state()


# --------------------------------------------------
# STATE
# --------------------------------------------------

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


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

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


# --------------------------------------------------
# STARTUP
# --------------------------------------------------

@app.on_event("startup")
def startup():

    initialize_level(
        current_level,
        load_checkpoint=True
    )


# --------------------------------------------------
# HEALTH
# --------------------------------------------------

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "message": "Maze Runner API is running"
    }


# --------------------------------------------------
# LEVELS
# --------------------------------------------------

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


# --------------------------------------------------
# CURRENT STATE
# --------------------------------------------------

@app.get("/api/state")
def state():

    with lock:
        return get_state()


# --------------------------------------------------
# CHANGE LEVEL
# --------------------------------------------------

@app.post("/api/level")
def change_level(request: LevelRequest):

    with lock:

        ensure_not_training()

        try:
            return initialize_level(
                request.level,
                load_checkpoint=True
            )

        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error)
            )


# --------------------------------------------------
# RESET LEVEL
# --------------------------------------------------

@app.post("/api/reset")
def reset():

    with lock:

        ensure_not_training()

        delete_checkpoint(current_level)

        initialize_level(
            current_level,
            load_checkpoint=False
        )

        return get_state()


# --------------------------------------------------
# NORMAL TRAINING API
# --------------------------------------------------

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

            save_current_checkpoint()

            return {
                **get_state(),
                "evaluation": evaluation
            }

        finally:
            training_active = False


# --------------------------------------------------
# RUN LEARNED AGENT
# --------------------------------------------------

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


# --------------------------------------------------
# WEBSOCKET LIVE TRAINING
# --------------------------------------------------

@app.websocket("/ws/train")
async def live_training(websocket: WebSocket):

    global training_active

    await websocket.accept()

    control = {
        "paused": False,
        "stopped": False
    }

    receiver_task = None
    session_started = False
    checkpoint_saved = False

    try:

        settings = await websocket.receive_json()

        request = TrainRequest(**settings)

        with lock:

            if training_active:

                await websocket.send_json({
                    "type": "error",
                    "message": (
                        "Another training session "
                        "is already active."
                    )
                })

                await websocket.close()
                return

            training_active = True
            session_started = True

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

            async def send_step(step_data):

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

        with lock:
            save_current_checkpoint()
            checkpoint_saved = True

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

        if session_started:

            with lock:

                # Preserve partial training if the user
                # stopped or disconnected unexpectedly.
                if not checkpoint_saved:

                    try:
                        save_current_checkpoint()
                    except Exception as error:
                        print(
                            f"Checkpoint save failed: {error}"
                        )

                training_active = False


# --------------------------------------------------
# SERVE FRONTEND
# --------------------------------------------------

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
