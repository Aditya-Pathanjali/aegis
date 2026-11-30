# Aegis: a maintenance analyst agent that can't make things up

> **Status:** the agents, the API, the web interface and a first evaluation are done. The evaluation's honest summary: the verifier makes answers somewhat better supported by evidence, and the analysis itself still ranks engines poorly. Details below.

A reliability engineer responsible for a fleet of engines asks: *"Which engines should we inspect first, and why?"* Aegis answers it from the engines' sensor data and a small library of reference documents. Every claim in the answer has to cite the query result or document passage it came from. A separate verifier checks each claim against that evidence, and anything it can't confirm is shown as rejected instead of being reported.

## The interface

* **Ask:** type a question or pick an example, choose whether every claim is checked and whether you want to approve the answer, and optionally upload your own CSV.
* **Watch it work:** the planner's subtasks fill in live, and each SQL query and document search appears as it runs.
* **Evidence trace:** the answer is drawn as lines from each source (a query result or a document passage) to the claims built on it, and on to the parts of the answer that cite them. Lines from rejected claims stop at the verifier. Select a claim to see the exact SQL and its result rows, with the claim's numbers marked, or the passage with the quoted words marked.
* **Review:** approve the answer, reject it, or send it back with a note the agents act on.
* **Fleet:** every engine's sensor history, drawn straight from the data rather than by the model.
* **Results:** the evaluation below, with every question and a link to each run.

It works on phones, tablets and desktops, in light and dark themes.

## What the evaluation measured

10 fixed questions (`data/eval/questions.json`), each answered twice on `gemini-3.5-flash-lite`: with the verifier on, and with it off. Both answers are graded the same way (`scripts/evaluate.py`, `aegis/evaluation/grading.py`):

| | Verifier on | Verifier off |
|---|---|---|
| Answer statements the run's evidence supports (judged by the verifier against everything the run gathered) | **86%** (43 of 50) | 80% (37 of 46) |
| Numbers in the answer found nowhere in that evidence (counted without a model) | **0 of 124** | 2 of 111 |
| Data facts correct (against values computed from the CSV) | 4 of 4 | 4 of 4 |
| Document answers correct (required terms) | 2 of 2 | 2 of 2 |
| Most urgent engine named first (against NASA's true remaining life) | 1 of 4 | 1 of 4 |
| Overlap with the truly most urgent engines | 30% | 35% |
| Model calls, all 10 questions | 154 | 118 |

What this does and doesn't show:

* With the verifier on, the agents made 50 claims and it rejected 12 of them; the answers it allowed contained no unsupported number. Without it, two numbers slipped in. Both were "26 columns", which is true, but no query result showed it: **unsupported means not backed by the evidence, not false**.
* The gap in supported statements (86% vs 80%) is from 10 questions answered once each. It is a direction, not a proven effect.
* **The verifier doesn't make a weak analysis right.** Both modes rank engines poorly: they favour engines with long histories, while NASA's answer key puts engines 20, 18 and 17 closest to failure. The rise in Ps30 (`sensor_11`), visible on the Fleet page, points at those engines; teaching the analyst to use such trends is the next improvement, and this evaluation will show whether it works.
* The judge is the same model that answers.

The full results, with every question and a link to each run, are on the app's **Results** page.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> P[Planner]
    P --> S{Next subtask}
    S -->|data| D[Data analyst<br/>describe_dataset, sql_query]
    S -->|documents| R[Researcher<br/>rag_search]
    D --> S
    R --> S
    S -->|all done| V[Verifier]
    V --> W[Writer]
    W --> G{Needs a person?}
    G -->|no| Done([Report])
    G -->|yes: interrupt| H[Approve / reject / re-analyse]
    H -->|re-analyse with feedback| P
    H -->|approve| Done
```

1. **Planner** splits the question into at most 6 subtasks for the data analyst or the researcher, checks that the plan is valid (roles, tools, no dependency cycles), and repairs it once if not.
2. **Data analyst** runs read-only SQL on the dataset (SQLite in memory). **Researcher** searches the reference documents. Each finding must cite the ID of a tool call or document chunk that actually happened in this run; invented IDs are dropped.
3. **Verifier** checks every claim against its cited evidence. Numbers in the claim must appear in the evidence (within 1%), and an LLM judge must quote the supporting text word for word. Claims that fail are rejected.
4. **Writer** builds the report from verified claims only, and cites which claims each sentence rests on. Citations to anything but a verified claim are dropped. Rejected claims are listed under limitations.
5. **Approval step**: the run pauses for a person when they asked to approve it, or when less than 80% of claims could be verified or any was contradicted. The person can approve, reject, or send the report back with feedback, which the planner and specialists then see.

The workflow is a LangGraph `StateGraph`. The approval step uses LangGraph's `interrupt` and its in-memory checkpointer. Everything runs in one Python process: the API starts each run on a worker thread and streams its progress to the browser with server-sent events.

## Data

* **Fleet snapshot** (`data/samples/fleet_snapshot.csv`): 20 turbofan engines from NASA's C-MAPSS FD001 test set. Each engine's history stops before it would fail. NASA's true remaining life for each engine is kept in `data/eval/` for scoring and is never shown to the agents.
* **Reference documents** (`corpus/`): excerpts from the C-MAPSS dataset readme, the NASA C-MAPSS User's Guide, FAA Advisory Circular 120-17B on reliability programs, and a data dictionary for the sensor columns. See [corpus/README.md](corpus/README.md) for sources and reuse terms.

## Run it

You need an API key for one model provider. The cheapest option is free: a Google Gemini key from [Google AI Studio](https://aistudio.google.com/apikey), used with `gemini-3.5-flash-lite` on the free tier. Free-tier requests are rate-limited, and Google may use free-tier content to improve its products. Anthropic and OpenAI keys work too.

1. Copy `.env.example` to `.env` and fill in the provider, model and key. For Gemini:

   ```
   AEGIS_PROVIDER=gemini
   AEGIS_MODEL=gemini-3.5-flash-lite
   GEMINI_API_KEY=your-key
   ```

2. Start it, either with [uv](https://docs.astral.sh/uv/):

   ```
   uv sync
   uv run aegis
   ```

   or with Docker:

   ```
   docker compose up --build
   ```

3. Open http://127.0.0.1:8000. The API's own documentation is at http://127.0.0.1:8000/docs.

   With uv, build the interface once first (it needs [Node.js](https://nodejs.org/) 20 or later): `cd web`, `npm ci`, `npm run build`. Docker builds it for you.

## API

| Method and path | What it does |
|---|---|
| `GET /api/health` | Whether the LLM is configured, document and chunk counts, sample dataset |
| `GET /api/dataset` | The sample dataset: columns, preview, per-engine cycle counts, columns that vary |
| `GET /api/dataset/series?column=sensor_11` | Each engine's smoothed history of one column, for charts |
| `GET /api/documents` | The reference documents loaded for search |
| `GET /api/evaluation` | The latest evaluation summary, or 404 when none has run |
| `POST /api/runs` | Start a run: JSON `{query, require_approval, verify_claims}`, or multipart with a CSV `file` |
| `GET /api/runs`, `GET /api/runs/{id}` | Run history; one run with its plan, claims, evidence, report and events |
| `GET /api/runs/{id}/events` | Live progress (server-sent events: `trace`, `status`, `end`) |
| `POST /api/runs/{id}/decision` | `{action: approve, reject or request_reanalysis, feedback}` |
| `POST /api/runs/{id}/cancel` | Stop a run before its next LLM call |

Finished runs are saved as JSON in `runs/`.

## Tests

```
uv run pytest
uv run ruff check .
```

The suite uses a scripted fake LLM with the real tools, so it needs no API key, network or Docker. Live tests against a real model run only when a key is configured.

The web app (in `web/`):

```
npm run typecheck
npm test                 # unit tests, on a recorded real run
npm run build
npx playwright test      # the built app in Chromium at phone, tablet and desktop sizes
```

For interface work, run `uv run aegis` and `npm run dev` side by side and open http://localhost:5173. After changing the API, regenerate the typed client: `uv run python scripts/export_openapi.py`, then `npm run gen:api` in `web/`.

## Project layout

```
aegis/agents/         planner, data analyst, researcher, verifier, writer
aegis/orchestration/  LangGraph workflow, routing, state
aegis/tools/          read-only SQL, dataset description, document search
aegis/rag/            chunking, embeddings, in-memory vector store
aegis/llm/            Gemini, Anthropic and OpenAI adapters, structured output, pricing
aegis/services/       run manager (threads, streaming, saving) and dataset loading
aegis/api/            FastAPI app and routes
web/                  React + TypeScript interface (Vite, Tailwind, Motion)
corpus/               reference documents
data/                 fleet snapshot, answer key, test sample
aegis/evaluation/     grading for the evaluation: ground truth, answer support, accuracy
scripts/              rebuild the data; run the evaluation; export the API schema
```

## Design notes

* **Why several agents:** planning, gathering evidence and checking it are separate jobs with different tools and permissions. The verifier is the important one: it doesn't trust the agents' claims, it re-checks them.
* **Why it is this small:** an earlier version ran on Postgres, Redis, a job queue, separate workers and a Docker sandbox for Python. None of that changed the answer's quality, so it was removed (it is kept on the `archive/distributed-v1` branch). Scaling out would mean a persistent checkpointer and a queue again.
* **Cost:** every LLM call's tokens and cost are recorded from `aegis/config/pricing.yaml`. A run shows its total, or "unknown" if a model has no price entry.
* **Rate limits:** Gemini's free tier allows 15 requests a minute. `AEGIS_LLM_REQUESTS_PER_MINUTE=14` spaces requests out across the whole app; a 429 is retried with backoff of up to a minute.

## Run the evaluation

```
uv run python scripts/evaluate.py
```

It runs every question with the verifier on and off (about 20 runs; roughly 45 minutes at 14 requests a minute), saves each graded run to `data/eval/runs/`, and writes `data/eval/results.json`. If it stops (a quota, a network error), run it again: it continues where it stopped.
