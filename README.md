
# Maze Runner — Reinforcement Learning Studio

A full-stack reinforcement learning project where a tabular Q-learning agent learns to navigate different maze environments.

## Tech Stack

- Python
- NumPy
- FastAPI
- HTML
- CSS
- JavaScript
- SVG
- Pytest

## Features

- Three predefined maze environments
- Tabular Q-learning
- Epsilon-greedy exploration
- Adjustable learning rate and discount factor
- Training reward and steps graphs
- Greedy policy playback
- Evaluation success rate
- Reset and maze selection
- Responsive web interface

## Project Structure

```text
Maze-Runner/
├── backend/
├── frontend/
├── tests/
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the application

```bash
uvicorn backend.main:app --reload
```

Open:

http://127.0.0.1:8000

## Run tests

```bash
pytest
```
