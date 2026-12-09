# ContextGuard web front end

The M6 app: upload a table (CSV, Excel, JSON or Parquet), watch the cleaning run, review each flagged cell with its evidence, download the cleaned file. A WebGL scene of about 22,400 dots shows each stage; the rest is plain HTML and CSS. No framework.

## Run it

```bash
cd app/web
npm install
npm run dev
```

Open http://localhost:5173. With no API address set it replays stored results for the three demo tables in `public/demo/` (Beers with its rule file `beers.yaml`, Soccer and Billionaire, about 200 rows each); the top bar then shows "Demo data". Only the demo tables can run in this mode. Each table has a `<name>.results.json` that holds what the final pipeline found on it; `scripts/build_demo_results.py` builds these from a pipeline run, and the stage timings of the animation are not measurements.

To use a real job API, copy `.env.example` to `.env` and set:

```
VITE_API_URL=https://<job API address>
VITE_MAX_UPLOAD_MB=20
VITE_POLL_MS=1000
```

`npm run build` writes a static site to `dist/`.

## Deploy on Vercel

Import the repository, set **Root Directory** to `app/web`, framework preset **Vite**, and add `VITE_API_URL` under Environment Variables. Nothing else is needed: the site is static and calls the job API from the browser, so the job API must allow CORS from the Vercel address (see `API.md`). Never put addresses or tokens in the repository; they live only in the environment variables.

## How it fits together

| File | What it does |
|---|---|
| `src/main.js` | screens, actions, the intro, and the run driver that follows the job's status |
| `src/views.js` | the HTML of each screen, as functions of the state |
| `src/state.js` | the one state object |
| `src/content.js` | stage names, mode descriptions, M5 results shown in How it works |
| `src/csv.js` | checks and previews the chosen CSV in the browser before upload |
| `src/api/client.js` | calls the job API (`API.md`) |
| `src/api/mock.js` | the same functions on the stored results of the demo tables, used when `VITE_API_URL` is empty |
| `src/engine/engine.js`, `shaders.js` | the dot scene; screens only call its exported functions |

The run screen never runs ahead of the server: each stage animation plays at least its own length, and the next stage starts only when the job's `status` reaches it. While the server is still busy, Detect keeps scanning and Model keeps thinking.

The modes change the scene as well as the colours: in safe mode repairs hover over their cells, in verified only a rule beam sweeps the grid and only confirmed repairs settle, in automatic the table moves faster and passed repairs snap into place.

When the API asks for access codes, the upload screen asks for one first; it is kept in this browser only and can be removed with Sign out. Long runs show an estimate of the time left and the queue, keep a link to the job in the address bar, list every job under My jobs, send a browser notification when the job finishes in a background tab, and offer a game while you wait (`src/game.js`): a portal on the run screen dives into Clean Run, a runner on a table of dots (jump the dirty cells, steer round broken columns, collect clean values), which shows the job's progress at the bottom and says when the table is ready. "Back to your table" rewinds out into the portal; the run waits, paused, until you step back in.

Respects `prefers-reduced-motion`. Without WebGL the app still works, without the scene.
