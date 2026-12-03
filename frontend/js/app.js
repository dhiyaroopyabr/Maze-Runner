
import { api } from "./api.js";

import { renderMaze } from "./maze.js";

import { renderChart } from "./charts.js";


let appState = null;

let activeMetric = "reward";

let isBusy = false;

let animationToken = 0;


const $ = selector =>
    document.querySelector(selector);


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

        $(selector).disabled = busy;

    });

    $("#train-button").textContent =
        busy ? "Training..." : "▶ Train agent";

}


function renderMetrics(evaluation = null) {

    $("#episode-count").textContent =
        appState.history.length.toLocaleString();

    $("#epsilon-value").textContent =
        Number(appState.epsilon).toFixed(3);


    if (evaluation) {

        $("#success-rate").innerHTML =
            `${evaluation.success_rate}<small>%</small>`;

        $("#average-reward").textContent =
            evaluation.average_reward.toFixed(1);

    } else {

        $("#success-rate").innerHTML =
            `—<small>%</small>`;

        $("#average-reward").textContent = "—";

    }

}


function renderApp(
    evaluation = null,
    position = null,
    path = []
) {

    if (!appState) return;

    renderMaze(
        appState,
        position,
        path
    );

    renderChart(
        appState.history || [],
        activeMetric
    );

    renderMetrics(evaluation);

    $("#maze-subtitle").textContent =
        `${appState.level} · ${appState.rows} × ${appState.cols} grid`;

}


// INITIALIZE APPLICATION

async function loadInitialData() {

    const [health, levels, state] = await Promise.all([

        api.health(),
        api.levels(),
        api.state()

    ]);


    appState = state;


    $("#connection-status").textContent =
        health.message;

    $("#status-dot").classList.add("online");


    // Populate level selector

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


    renderApp();

    setMessage(
        "Engine connected. Train the agent to learn a route."
    );

}


// TRAIN AGENT

async function trainAgent() {

    if (isBusy) return;

    setBusy(true);

    setMessage(
        "Training the Q-learning agent. Please wait..."
    );


    try {

        const result = await api.train({

            episodes: Number(
                $("#episodes-slider").value
            ),

            alpha: Number(
                $("#alpha-slider").value
            ),

            gamma: Number(
                $("#gamma-slider").value
            )

        });


        appState = result;

        renderApp(result.evaluation);


        setMessage(
            `Training complete: ${result.history.length} episodes. ` +
            `Evaluation success rate: ${result.evaluation.success_rate}%.`
        );

    }

    catch (error) {

        setMessage(
            `Training failed: ${error.message}`
        );

    }

    finally {

        setBusy(false);

    }

}


// RUN LEARNED AGENT

async function runAgent() {

    if (isBusy) return;

    setBusy(true);

    animationToken++;

    const currentAnimation = animationToken;


    setMessage(
        "Running the learned greedy policy..."
    );


    try {

        const result = await api.run();

        const path = result.path || [];

        const delay = 230;


        for (let index = 0; index < path.length; index++) {

            if (currentAnimation !== animationToken) {
                return;
            }

            renderMaze(
                appState,
                path[index],
                path.slice(0, index + 1)
            );

            await new Promise(resolve =>
                setTimeout(resolve, delay)
            );

        }


        renderMetrics(result.evaluation);


        if (result.success) {

            setMessage(
                `Goal reached in ${result.steps} steps. ` +
                `Evaluation success rate: ${result.evaluation.success_rate}%.`
            );

        } else {

            setMessage(
                `Run ended after ${result.steps} steps without reaching the goal. ` +
                "Train the agent more and try again."
            );

        }

    }

    catch (error) {

        setMessage(
            `Could not run agent: ${error.message}`
        );

    }

    finally {

        setBusy(false);

    }

}


// RESET PROJECT

async function resetProject() {

    if (isBusy) return;

    setBusy(true);

    animationToken++;


    try {

        appState = await api.reset();

        renderApp();

        setMessage(
            "Maze and Q-table reset. Ready for a fresh training run."
        );

    }

    catch (error) {

        setMessage(
            `Reset failed: ${error.message}`
        );

    }

    finally {

        setBusy(false);

    }

}


// CHANGE MAZE LEVEL

async function changeLevel(event) {

    if (isBusy) return;

    setBusy(true);

    animationToken++;


    try {

        appState = await api.changeLevel(
            event.target.value
        );

        renderApp();

        setMessage(
            "New maze loaded. The agent has a fresh Q-table."
        );

    }

    catch (error) {

        setMessage(
            `Could not change maze: ${error.message}`
        );

    }

    finally {

        setBusy(false);

    }

}


// EVENT LISTENERS

$("#train-button").addEventListener(
    "click",
    trainAgent
);

$("#run-button").addEventListener(
    "click",
    runAgent
);

$("#reset-button").addEventListener(
    "click",
    resetProject
);

$("#level-select").addEventListener(
    "change",
    changeLevel
);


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

        $(output).textContent =
            format(event.target.value);

    });

});


// START APPLICATION

loadInitialData().catch(error => {

    $("#connection-status").textContent =
        "Backend unavailable";

    setMessage(
        `Could not connect to backend: ${error.message}. ` +
        "Start FastAPI and refresh this page."
    );

    $("#status-dot").classList.remove("online");

});
