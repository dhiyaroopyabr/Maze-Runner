
import { api } from "./api.js";
import { renderMaze } from "./maze.js";
import { renderChart } from "./charts.js";

let appState = null;
let activeMetric = "reward";
let isBusy = false;
let trainingSocket = null;
let trainingPaused = false;

const $ = selector => document.querySelector(selector);

const sleep = ms =>
    new Promise(resolve => setTimeout(resolve, ms));


function setMessage(message) {
    $("#action-message").textContent = message;
}


function setBusy(busy) {
    isBusy = busy;

    [
        "#train-button",
        "#run-button",
        "#reset-button",
        "#level-select"
    ].forEach(selector => {
        const element = $(selector);
        if (element) element.disabled = busy;
    });

    $("#train-button").textContent =
        busy ? "Training live..." : "▶ Train agent";
}


function createLiveControls() {
    const controls = $(".controls");

    if (!controls || $("#pause-button")) return;

    const pauseButton = document.createElement("button");
    pauseButton.id = "pause-button";
    pauseButton.className = "button button-secondary";
    pauseButton.textContent = "Ⅱ Pause";
    pauseButton.disabled = true;

    const stopButton = document.createElement("button");
    stopButton.id = "stop-button";
    stopButton.className = "button button-ghost";
    stopButton.textContent = "■ Stop";
    stopButton.disabled = true;

    controls.append(pauseButton, stopButton);

    pauseButton.addEventListener("click", togglePause);
    stopButton.addEventListener("click", stopTraining);
}


function renderMetrics(evaluation = null) {
    $("#epsilon-value").textContent =
        Number(appState.epsilon).toFixed(3);

    if (evaluation) {
        $("#success-rate").innerHTML =
            `${evaluation.success_rate}<small>%</small>`;

        $("#average-reward").textContent =
            Number(evaluation.average_reward).toFixed(1);
    }
}


function renderApp(evaluation = null, position = null, path = []) {
    if (!appState) return;

    renderMaze(appState, position, path);

    renderChart(
        appState.history || [],
        activeMetric
    );

    renderMetrics(evaluation);

    $("#maze-subtitle").textContent =
        `${appState.level} · ${appState.rows} × ${appState.cols} grid`;
}


function setLiveControls(enabled) {
    $("#pause-button").disabled = !enabled;
    $("#stop-button").disabled = !enabled;

    if (!enabled) {
        $("#pause-button").textContent = "Ⅱ Pause";
        trainingPaused = false;
    }
}


// INITIALIZE

async function loadInitialData() {
    const [health, levels, state] = await Promise.all([
        api.health(),
        api.levels(),
        api.state()
    ]);

    appState = state;

    $("#connection-status").textContent = health.message;
    $("#status-dot").classList.add("online");

    const select = $("#level-select");
    select.innerHTML = "";

    levels.levels.forEach(level => {
        const option = document.createElement("option");

        option.value = level.name;
        option.textContent =
            `${level.name} · ${level.rows}×${level.cols}`;

        select.appendChild(option);
    });

    select.value = state.level;

    createLiveControls();
    renderApp();

    setMessage(
        "Engine connected. Start live training to watch the agent learn."
    );
}


// LIVE TRAINING

function trainAgent() {
    if (isBusy) return;

    const episodes = Number($("#episodes-slider").value);
    const alpha = Number($("#alpha-slider").value);
    const gamma = Number($("#gamma-slider").value);

    const protocol =
        window.location.protocol === "https:" ? "wss:" : "ws:";

    const socketUrl =
        `${protocol}//${window.location.host}/ws/train`;

    trainingSocket = new WebSocket(socketUrl);

    setBusy(true);
    setLiveControls(true);

    $("#pause-button").disabled = false;
    $("#stop-button").disabled = false;

    setMessage("Connecting to live training...");

    trainingSocket.addEventListener("open", () => {
        trainingSocket.send(JSON.stringify({
            episodes,
            alpha,
            gamma,
            speed: 0.04
        }));

        setMessage("Live training started. Watch the agent explore!");
    });

    trainingSocket.addEventListener("message", event => {
        const message = JSON.parse(event.data);

        handleTrainingMessage(message);
    });

    trainingSocket.addEventListener("error", () => {
        setMessage("WebSocket connection error. Check the backend terminal.");
    });

    trainingSocket.addEventListener("close", () => {
        setBusy(false);
        setLiveControls(false);
        trainingSocket = null;
    });
}


function handleTrainingMessage(message) {
    if (message.type === "step") {
        // The agent's actual position from the backend.
        renderMaze(appState, message.position);

        $("#epsilon-value").textContent =
            Number(message.epsilon).toFixed(3);

        setMessage(
            `Episode ${message.episode}/${message.total_episodes} · ` +
            `Step ${message.step} · ` +
            `Current reward ${message.total_reward}`
        );

        return;
    }

    if (message.type === "episode") {
        appState.history = message.history;
        appState.epsilon = message.epsilon;

        // Update the learning graph after every episode.
        renderChart(appState.history, activeMetric);

        $("#epsilon-value").textContent =
            Number(message.epsilon).toFixed(3);

        const record = message.record;

        setMessage(
            `Episode ${message.episodes_completed}/${message.total_episodes} completed · ` +
            `Reward: ${record.reward} · ` +
            `Steps: ${record.steps} · ` +
            `Success: ${record.success ? "Yes" : "No"}`
        );

        return;
    }

    if (message.type === "complete") {
        appState = message.state;

        renderApp(message.evaluation);

        setMessage(
            `${message.stopped ? "Training stopped" : "Training completed"} · ` +
            `${appState.history.length} episodes · ` +
            `Evaluation success rate: ${message.evaluation.success_rate}%`
        );

        return;
    }

    if (message.type === "error") {
        setMessage(`Training error: ${message.message}`);
    }
}


// PAUSE / RESUME

function togglePause() {
    if (!trainingSocket || trainingSocket.readyState !== WebSocket.OPEN) {
        return;
    }

    trainingPaused = !trainingPaused;

    trainingSocket.send(JSON.stringify({
        command: trainingPaused ? "pause" : "resume"
    }));

    $("#pause-button").textContent =
        trainingPaused ? "▶ Resume" : "Ⅱ Pause";

    setMessage(
        trainingPaused
            ? "Training paused."
            : "Training resumed."
    );
}


// STOP

function stopTraining() {
    if (!trainingSocket || trainingSocket.readyState !== WebSocket.OPEN) {
        return;
    }

    trainingSocket.send(JSON.stringify({
        command: "stop"
    }));

    setMessage("Stopping training...");
    $("#stop-button").disabled = true;
}


// RUN LEARNED AGENT

async function runAgent() {
    if (isBusy) return;

    setBusy(true);

    setMessage("Running the learned greedy policy...");

    try {
        const result = await api.run();

        const path = result.path || [];

        for (let index = 0; index < path.length; index++) {
            renderMaze(
                appState,
                path[index],
                path.slice(0, index + 1)
            );

            await sleep(230);
        }

        renderMetrics(result.evaluation);

        setMessage(
            result.success
                ? `Goal reached in ${result.steps} steps.`
                : `Run ended after ${result.steps} steps without reaching the goal.`
        );

    } catch (error) {
        setMessage(`Could not run agent: ${error.message}`);

    } finally {
        setBusy(false);
    }
}


// RESET

async function resetProject() {
    if (isBusy) return;

    setBusy(true);

    try {
        appState = await api.reset();

        renderApp();

        setMessage(
            "Maze and Q-table reset. Ready for a fresh training run."
        );

    } catch (error) {
        setMessage(`Reset failed: ${error.message}`);

    } finally {
        setBusy(false);
    }
}


// CHANGE LEVEL

async function changeLevel(event) {
    if (isBusy) return;

    setBusy(true);

    try {
        appState = await api.changeLevel(event.target.value);

        renderApp();

        setMessage(
            "New maze loaded. The agent has a fresh Q-table."
        );

    } catch (error) {
        setMessage(`Could not change maze: ${error.message}`);

    } finally {
        setBusy(false);
    }
}


// EVENT LISTENERS

$("#train-button").addEventListener("click", trainAgent);
$("#run-button").addEventListener("click", runAgent);
$("#reset-button").addEventListener("click", resetProject);
$("#level-select").addEventListener("change", changeLevel);


// CHART SWITCHING

document.querySelectorAll(".chart-tab").forEach(button => {
    button.addEventListener("click", () => {
        document.querySelectorAll(".chart-tab").forEach(tab => {
            tab.classList.remove("active");
        });

        button.classList.add("active");

        activeMetric = button.dataset.metric;

        renderChart(
            appState?.history || [],
            activeMetric
        );
    });
});


// SLIDER VALUE DISPLAY

[
    [
        "#alpha-slider",
        "#alpha-value",
        value => Number(value).toFixed(2)
    ],
    [
        "#gamma-slider",
        "#gamma-value",
        value => Number(value).toFixed(2)
    ],
    [
        "#episodes-slider",
        "#episodes-value",
        value => Number(value).toLocaleString()
    ]
].forEach(([slider, output, format]) => {
    $(slider).addEventListener("input", event => {
        $(output).textContent = format(event.target.value);
    });
});


// START

loadInitialData().catch(error => {
    $("#connection-status").textContent = "Backend unavailable";

    setMessage(
        `Could not connect to backend: ${error.message}`
    );

    $("#status-dot").classList.remove("online");
});
