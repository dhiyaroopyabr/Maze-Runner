
const API_BASE = "";

async function request(path, options = {}) {

    const response = await fetch(`${API_BASE}${path}`, {

        headers: {
            "Content-Type": "application/json",
            ...(options.headers || {})
        },

        ...options

    });

    const payload = await response.json().catch(() => ({}));

    if (!response.ok) {

        throw new Error(
            payload.detail || `Request failed: ${response.status}`
        );

    }

    return payload;
}


export const api = {

    health: () =>
        request("/api/health"),

    levels: () =>
        request("/api/levels"),

    state: () =>
        request("/api/state"),

    changeLevel: (level) =>
        request("/api/level", {
            method: "POST",
            body: JSON.stringify({ level })
        }),

    reset: () =>
        request("/api/reset", {
            method: "POST"
        }),

    train: (settings) =>
        request("/api/train", {
            method: "POST",
            body: JSON.stringify(settings)
        }),

    run: () =>
        request("/api/run", {
            method: "POST"
        })

};
