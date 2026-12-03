
export function renderMaze(state, animatedPosition = null, path = []) {

    const grid = document.querySelector("#maze-grid");

    const maze = state.maze;

    const rows = maze.length;
    const cols = maze[0].length;

    const position = animatedPosition || state.agent_position;

    const visited = new Set(
        path.map(([r, c]) => `${r},${c}`)
    );

    grid.style.setProperty("--cols", cols);

    grid.style.gridTemplateRows =
        `repeat(${rows}, minmax(0, 1fr))`;

    grid.innerHTML = "";


    maze.forEach((row, r) => {

        row.forEach((symbol, c) => {

            const cell = document.createElement("div");

            cell.className = "maze-cell";

            cell.setAttribute("role", "gridcell");

            cell.setAttribute(
                "aria-label",
                `Row ${r + 1}, column ${c + 1}`
            );


            // Wall

            if (symbol === "#") {
                cell.classList.add("wall");
            }


            // Start

            if (symbol === "S") {

                cell.classList.add("start");

                cell.innerHTML =
                    '<span class="cell-letter">S</span>';

            }


            // Goal

            if (symbol === "G") {

                cell.classList.add("goal");

                cell.innerHTML =
                    '<span class="cell-letter">G</span>';

            }


            // Visited cells

            if (visited.has(`${r},${c}`)) {

                cell.classList.add("visited");

            }


            // Current agent position

            if (
                position &&
                position[0] === r &&
                position[1] === c
            ) {

                cell.classList.add("agent");

                cell.innerHTML = "";

            }


            grid.appendChild(cell);

        });

    });

}
