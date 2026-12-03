
const SVG_NS = "http://www.w3.org/2000/svg";


function createSVGElement(tag, attributes = {}, text = "") {

    const element = document.createElementNS(
        SVG_NS,
        tag
    );

    Object.entries(attributes).forEach(([key, value]) => {

        element.setAttribute(key, value);

    });

    if (text !== "") {
        element.textContent = text;
    }

    return element;
}


export function renderChart(history, metric = "reward") {

    const svg = document.querySelector("#learning-chart");

    const width = 600;
    const height = 300;

    const padding = {
        top: 18,
        right: 18,
        bottom: 38,
        left: 48
    };

    const plotWidth =
        width - padding.left - padding.right;

    const plotHeight =
        height - padding.top - padding.bottom;


    const data = history.length
        ? history
        : [{ episode: 0, reward: 0, steps: 0 }];


    const values = data.map(item =>
        Number(item[metric] ?? 0)
    );

    let minValue = Math.min(...values);
    let maxValue = Math.max(...values);

    if (minValue === maxValue) {
        minValue -= 1;
        maxValue += 1;
    }

    const margin = (maxValue - minValue) * 0.12;

    minValue -= margin;
    maxValue += margin;

    const maxEpisode = Math.max(
        10,
        data[data.length - 1].episode
    );


    const x = episode =>
        padding.left +
        (episode / maxEpisode) * plotWidth;


    const y = value =>
        padding.top +
        plotHeight -
        (
            (value - minValue) /
            (maxValue - minValue)
        ) * plotHeight;


    svg.setAttribute(
        "viewBox",
        `0 0 ${width} ${height}`
    );

    svg.innerHTML = "";


    // Horizontal grid lines and labels

    for (let i = 0; i <= 4; i++) {

        const value =
            minValue +
            (maxValue - minValue) * i / 4;

        const yy = y(value);


        svg.appendChild(
            createSVGElement("line", {
                x1: padding.left,
                y1: yy,
                x2: width - padding.right,
                y2: yy,
                stroke: "#263650",
                "stroke-dasharray": "4 5"
            })
        );


        svg.appendChild(
            createSVGElement("text", {
                x: padding.left - 9,
                y: yy + 4,
                fill: "#94a3b8",
                "font-size": 10,
                "text-anchor": "end",
                "font-family": "DM Mono"
            }, String(Math.round(value)))
        );

    }


    // X-axis labels

    for (let i = 0; i <= 5; i++) {

        const episode = Math.round(
            maxEpisode * i / 5
        );

        svg.appendChild(
            createSVGElement("text", {
                x: x(episode),
                y: height - 13,
                fill: "#94a3b8",
                "font-size": 10,
                "text-anchor": "middle",
                "font-family": "DM Mono"
            }, String(episode))
        );

    }


    // Axes

    svg.appendChild(
        createSVGElement("line", {
            x1: padding.left,
            y1: padding.top,
            x2: padding.left,
            y2: padding.top + plotHeight,
            stroke: "#52647f"
        })
    );

    svg.appendChild(
        createSVGElement("line", {
            x1: padding.left,
            y1: padding.top + plotHeight,
            x2: width - padding.right,
            y2: padding.top + plotHeight,
            stroke: "#52647f"
        })
    );


    // Raw episode values

    const rawPoints = data.map(item =>

        `${x(item.episode)},${y(item[metric])}`

    ).join(" ");


    svg.appendChild(
        createSVGElement("polyline", {
            points: rawPoints,
            fill: "none",
            stroke: "#8b5cf6",
            "stroke-width": 1.5,
            "stroke-opacity": 0.8
        })
    );


    // Moving average

    const averages = data.map((item, index) => {

        const window = data.slice(
            Math.max(0, index - 4),
            index + 1
        );

        return window.reduce(
            (sum, entry) =>
                sum + Number(entry[metric]),
            0
        ) / window.length;

    });


    const averagePoints = data.map((item, index) =>

        `${x(item.episode)},${y(averages[index])}`

    ).join(" ");


    svg.appendChild(
        createSVGElement("polyline", {
            points: averagePoints,
            fill: "none",
            stroke: "#22d3ee",
            "stroke-width": 2.7,
            "stroke-linecap": "round",
            "stroke-linejoin": "round"
        })
    );


    // Last point

    const last = data[data.length - 1];

    svg.appendChild(
        createSVGElement("circle", {
            cx: x(last.episode),
            cy: y(last[metric]),
            r: 4.5,
            fill: "#22d3ee",
            stroke: "#131f35",
            "stroke-width": 2
        })
    );


    // Chart subtitle

    document.querySelector(
        "#chart-subtitle"
    ).textContent = metric === "reward"
        ? "Episode reward over training"
        : "Steps per episode over training";

}
