# Monotone Monitoring

Code for *Acting Early on Sub‑Agent Signals: Open‑Ended, Monotone Monitoring for
Lower Latency*. The paper is included as [`paper.pdf`](paper.pdf).

An orchestrator usually learns a sub‑agent's task state only from its final report, so
it acts late, waiting on a sub‑agent that is already doomed. This repo implements an
architecture that closes that gap. Every sub‑agent tool call appends two things to a
shared, append‑only ledger: a **runtime‑written result** the sub‑agent can neither
fabricate nor retract, and the sub‑agent's **grounded note** on it (its interpretation
plus what it will do next). A central orchestrator reads this stream **across all its
sub‑agents**, together with goal context no sub‑agent has, and runs a **probabilistic
assessor** over it under a **monotone predicate** — *has an irreversible blocker been
established?* — that returns a probability, not text. When the probability crosses a
threshold the orchestrator acts in real time: abort the doomed sub‑agent and reassign
the freed capacity, or dispatch a recovery action (repair/restock) and resume.

Two monotonicities make acting early safe from retraction: the receipt stream is
append‑only and the predicate over it is retraction‑free, so a correctly identified
blocker is never overturned by a later receipt (correctness itself is the measured
false‑abort rate, not a guarantee). The monitor is run unchanged across two simulated
domains — a **kitchen** (dish assembly) and an **ops** incident‑response loop — and over
two interchangeable assessor backends — OpenAI's Decisions API (`gpt‑6‑luna`) and
TypeSafe's Jev — so a result that holds for both is a property of the architecture, not
of one model.

Everything here is deterministic and seeded; the scripted experiments need no API key.
Live runs (real `gpt‑5` cooks, the two assessors) read keys from `.env` (see below).

## Layout

| Package | Role |
| --- | --- |
| `jobshop/` | Generic discrete‑event engine: `state.py` (entities + `apply`, the single mutation path), `events.py` (the clock moves only here), `arrivals.py` (seeded Poisson orders), `stock.py`, `stations.py`, `injection.py`, `rng.py` (independent seeded substreams). |
| `kitchen/` | The kitchen skin: `config.yaml`, `recipes.yaml` (with substitution tables), `tools.py` (tool defs), `build.py` (`build_kitchen(seed)` → a seeded world). |
| `receipts/` | `ledger.py` (append‑only SQLite, HMAC hash‑chain, results blob store, grounded‑note channel), `wrapper.py` (signs and appends a receipt from the actual tool result before it returns). |
| `gist/` | `projection.py` (ledger → monotone view, a pure function supporting "as of receipt k"), `predicates.py` (the monotone predicates). |
| `cook/` | `scripted.py` (deterministic cook), `llm.py`/`agent.py` (real‑LLM cooks over the same interface), `client.py` (async OpenAI client), `cache.py` (record/replay by prompt hash), `prompt.py`. |
| `monitor/` | `gate.py` (receipt → view → predicates → optional model → verdict), `decisions.py` (the classifier seam; reads the global receipt stream + the task's own notes), `sprt.py`, `policy.py`, `log.py`. |
| `orchestrator/` | `contracts.py`, `queue.py`, `scheduler.py`, `hooks.py`, `arms.py` (the monitor arms behind one `Verdict` interface), `runner.py` (N cooks over one event loop). |
| `experiments/` | One module per result (see below). `assessors.py` is the two‑backend abstraction (OpenAI Decisions + TypeSafe Jev). |
| `config/` | `env.py` — loads `.env`, model strings, rate limits. |

## Experiments

Each module maps to a section of the paper. Scripted runs are free; the ones marked
**(live)** call real models and need a key in `.env`.

| Result | Module |
| --- | --- |
| Capability ladder, monotone predicate (§5.1) **(live)** | `experiments/open_ladder.py`, `experiments/open_gist.py` |
| Fact‑blind doom, scripted + real cooks (§5.2) **(live)** | `experiments/factblind.py`, `experiments/factblind_real.py` |
| Continuation / reclaimed latency, real‑agent forage (§5.3) **(live)** | `experiments/forage.py`, `experiments/forage_open.py`, `experiments/forage_real.py` |
| Operating‑point frontier at scale, kitchen + ops, 2 assessors (§5.4) | `experiments/forage_scale.py`, `experiments/ops.py` |
| Realized recovery under load, repair + restock (§5.5) | `experiments/loaded.py` |
| Cross‑stream doom, two cooks sharing one oven, per‑cook vs global stream (§5.6) **(live)** | `experiments/crossstream.py` |
| System‑level interactivity ledger (§5.8) | `experiments/interactivity.py` |

```bash
uv run pytest -q                          # 60 tests, scripted, ~13s, no key needed
uv run python -m experiments.sweep        # scripted operating-point sweep (free)
uv run python -m experiments.loaded       # recovery under load (free)
uv run python -m experiments.crossstream  # cross-stream (live; needs .env)
```

Results are written under `results/` (git‑ignored) and regenerate on each run.

## Assessor backends and keys

The decision model is a **probabilistic assessor** queried with a yes/no predicate. Two
independent backends sit behind `experiments/assessors.py`:

- **OpenAI Decisions API** (`gpt‑6‑luna`), read from `OPENAI_API_KEY`.
- **TypeSafe Jev** (via its `Noul` primitive), read from `JEV_API_KEY` (or the SDK's
  `TYPESAFE_API_KEY`).

Put them in a `.env` at the repo root (git‑ignored). No key is needed for the scripted
experiments or the test suite; live cook runs cache decisions by prompt hash, so a
repeated run replays from cache.

## License

MIT. See [LICENSE](LICENSE).
