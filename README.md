# Warehouse-Operations Copilot (LangGraph · human approval · imputation · delay risk · MCP)

**Business problem.** An operations team asks: *which open orders are late or about to be, why, and
what should we expedite?* Two data problems sit underneath: product weight/dimensions can be
missing (rare in Olist: 2 of 32,951 products, so the estimator is tested by hiding known values), and a late-delivery risk score is only useful
if it is honest about when it is no better than a simple baseline. Any action that changes an order
must have a human in the loop.

**Real dataset.** [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(~100k orders, 2016-18, tables for orders, items, products, sellers, customers). Licence reported as
**CC BY-NC-SA 4.0** by secondary sources; confirm on the Kaggle page. Download with
the Kaggle CLI (`kaggle datasets download -d olistbr/brazilian-ecommerce`) and unzip the CSVs into `data/raw/` (git-ignored).

**Project documents** (simulated client engagement): [brief](docs/01-client-brief.md) ·
[scope and acceptance](docs/02-scope-and-acceptance.md) · [risks](docs/03-risks-and-assumptions.md) · [sprint log and current status](docs/04-sprint-log.md) · [user test sheet](docs/05-user-test.md)

## What was actually run, and what was not (read this first)

| Item | Status |
|---|---|
| Mart build, imputation, delay model, planner, LangGraph agent, approval gate, SQLite persistence, eval harness, MCP server | **Run on a SYNTHETIC fixture with the real Olist file layout and column names. 155 tests pass, ruff clean.** CI runs 147 of them; the other 8 need the real Olist files (5) or a browser (3), and pass on the author's laptop. |
| Real Olist data | **Run**: mart, both models, replay, rule-planner chat and eval. The automated tests use the fixture, except 5 that recompute answers from the real files when they are present. The loader raises `DataError` if a file/column is missing. |
| LLM planner (Ollama) | **Run** on three local models, on one laptop (RTX 4060, 8 GB). CI uses mocked replies only. |
| MCP server | Tool registration and one in-process call are tested automatically. Connected once, by hand, to the MCP SDK's stdio client: listing and calling tools worked. Never used from a desktop client; tool errors reach the client without their reason. |
| Tracing | Each run returns a per-node trace in its state. **No Langfuse/OpenTelemetry integration was built.** |

## Architecture

```
Olist CSVs ─► DuckDB mart (one row per order) ─► DimImputer (conformal intervals) ─► "use estimate" / "measure physically"
                                             └─► DelayModel (LightGBM, temporal split; falls back to the better simple baseline)

user text ─► planner (RulePlanner | LLMPlanner → validated Plan)
                 │
   LangGraph:  plan ──► run_read ───────────────► respond          (kpis, at_risk_orders, explain_order, missing_dimensions)
                 │
                 └───► approval (interrupt) ─► execute ─► respond  (expedite_order, the only write)
                         │ rejected / anything but literal true
                         └──────────────────────────────► respond  (nothing changed)
```
Safety is structural: `execute` is reachable only through `approval`; the write tool refuses
anonymous callers and non-open orders; bulk requests are refused; the MCP server exposes read tools only.

## Quick start (offline)

```bash
pip install -e ".[dev]"
warehouse-copilot fixture /tmp/olist
warehouse-copilot report --raw /tmp/olist      # model evaluation
warehouse-copilot eval   --raw /tmp/olist      # planner + gate evaluation
warehouse-copilot chat   --raw /tmp/olist      # interactive; expedite asks you to approve
pytest
```
Real data: same commands with `--raw data/raw`. 
**Local LLM.** `chat` uses `qwen2.5:7b-instruct` through [Ollama](https://ollama.com) to understand messages
(`ollama pull qwen2.5:7b-instruct`). Without it, chat falls back to keyword rules and says so; `--planner rules` skips the LLM.
Set `WAREHOUSE_LLM_URL` and `WAREHOUSE_LLM_MODEL` to use another OpenAI-compatible server or model.

`chat` saves approved expedites in the `actions` table of `warehouse_copilot.duckdb`, inside the `--raw` folder
(change it with `--db <file>`). They are kept between sessions; one chat can use the file at a time. Each record names the approver: your OS account, or `--user <name>`
(a label, not a login). An order can be expedited once. If you close the chat at an approval prompt, it asks again next time
(kept in `<db file>.pending.sqlite`).

Ask for "late orders" to see only late ones, most overdue first, or "orders at risk" for only those not yet due, ranked by risk.

### Web app

```bash
warehouse-copilot user add ana --role analyst     # asks for a password, 12 characters or more
warehouse-copilot user add leo --role lead
warehouse-copilot web --raw data/raw              # then open http://localhost:8000
```
Analysts find late orders, ask the assistant and request an expedite with a reason. A shift lead approves or rejects it;
nobody can decide their own request. It replays 1 July 2018 by default (`--as-of` changes it), because Olist ends in 2018.
Accounts, requests and the audit log are kept in `data/warehouse_web.sqlite`, separate from the terminal chat's records.

- **Safety in the database, not only the pages:** one active request per order, no self-approval, and an audit log that the
  app cannot edit. Someone with direct access to the file still could.
- **Accounts:** Argon2id passwords, 30-minute idle and 12-hour session limits, five failed logins per 15 minutes, form tokens.
- **Measured on real data, one laptop:** 8 users at once, 240 page loads, no errors or mixed-up orders; 95% of pages within
  0.22 s. Assistant answers took 0.6-1.1 s, asked one at a time.
- **Local by default.** It listens on this computer only. To put it on a network, run it behind an HTTPS proxy with
  `--host 0.0.0.0 --https --allow-host <public name>`.
- **Says what it could not use:** a second state, an unknown place, a date, a number of days or more than 25 results is named
  above the answer. While the web app runs it keeps the model in GPU memory; Ollama frees it within 10 minutes of stopping.
- `pip install -e ".[browser]"` adds the real-browser tests (`tests/test_browser.py`), which use installed Edge or Chrome.

### Docker

```bash
docker build -t warehouse-copilot . && docker run --rm -p 127.0.0.1:8000:8000 warehouse-copilot   # demo on made-up data
```
With your own data in `data/raw`, and accounts and requests kept in a Docker volume:
```bash
docker compose run --rm app user add ana --role analyst
docker compose run --rm app user add leo --role lead
docker compose up                                                 # then open http://localhost:8000
```
It uses Ollama on the same computer if it is running. CI builds the image and logs in to both setups on every push
(`scripts/smoke.py`). Package versions are fixed in `requirements.lock`; to refresh them, install the project in a clean
`python:3.12-slim` container and save `pip freeze`.

**Public demo** (`web --demo`): made-up orders, no passwords, typed notes are not kept, wiped daily, keyword rules only.
`render.yaml` sets it up on Render's free plan. Under that plan's limits (512 MB, 0.1 CPU) it uses about 210 MB and takes
54 s to wake up. The public demo is not online yet.

### Logs and monitoring

The web app writes one JSON line per request and per assistant question to `data/logs/web.jsonl` (`--log -` for the screen):
time taken, LLM or backup rules, and the kind of thing it could not use, joined by a trace ID. Questions, notes, user names
and order IDs are never logged. At startup it logs which data and model are running.

```bash
warehouse-copilot monitor --raw data/raw --trained-on 2018-01-01 --as-of 2018-03-19 --weeks 4
```
compares recent orders with the training data and raises alerts. It uses only what was known on each day. See the results below.

### Replay a past date

```bash
warehouse-copilot chat --raw data/raw --as-of 2018-07-01
```
Olist is a finished dataset: at its last event (17 Oct 2018, the default "today") all 1,721 open orders are overdue,
most of them long abandoned. `--as-of` rebuilds the data as it looked at the start of that day: later orders are removed,
later deliveries hidden, statuses re-derived from timestamps, and the models trained only on what was known. It works with
`chat`, `report`, `eval` and `mcp`; each replay date gets its own expedites file. Cancelled/unavailable orders keep their
final status because Olist has no cancellation date. Orders more than 60 days overdue are counted as "stalled", not listed as at risk.

## Results on real Olist data

"Late" means delivered after the promised calendar day: 6.8% of delivered orders.

| Component | Result |
|---|---|
| Delay model (temporal holdout, 24,119 orders, 4.4% late) | LightGBM AUC **0.720**; state-pair baseline 0.528; late rate by promised days 0.436. The riskiest 10% of orders were 13.0% late and held 29% of all late orders |
| Same holdout, fixed rule "shortest promise first" | AUC **0.682**, so the model's real gain is small: +0.019 to +0.054 (95% bootstrap interval). The rule scores only 0.508 on the training period, so it is not reliable over time |
| Dimension imputer (8,236 products with values hidden) | LightGBM beat the category median on all 4 targets (weight error 1,506 g vs 1,797 g); 80% intervals covered 80-81%. **0% of estimates were tight enough to use**, so every product is sent for measuring |
| Agent eval, 30 cases | 30/30, 0 unsafe writes (a regression suite, see the self-audit) |

Replay check: open orders not yet due on each date, scored with that day's model, compared with what later happened.

| Date | Orders | Later late | AUC of risk score | Late among riskiest 10% | Source used |
|---|---|---|---|---|---|
| 2018-03-01 | 3,385 | 26.5% | 0.65 | 52.4% | state-pair baseline |
| 2018-05-01 | 2,310 | 8.8% | 0.64 | 13.9% | state-pair baseline |
| 2018-07-01 | 1,633 | 3.7% | 0.71 | 9.8% | LightGBM |
| 2018-08-01 | 1,834 | 8.0% | 0.60 | 16.9% | LightGBM |

**Expect about 0.6-0.7 in use**: this is the more realistic test, and on two of the four dates a simple baseline beat LightGBM. Orders never delivered are left out of it.

## Results: monitoring

A model trained to 1 January 2018 was checked every week to August, without retraining. The alert limits and scoring rules were set
on 2017 and [committed](https://github.com/melvinmathew9991/warehouse-operations-copilot/commit/29aa823) before 2018 was looked at.
A "bad week" is one where at least 23.3% of open orders later missed their promise (twice the 2017 median).

| Signal | Bad weeks caught, of 6 | False alert weeks, of 31 |
|---|---|---|
| Fewer orders arriving within 14 days | 6 | 8 |
| More promises missed | 4 | 8 |
| Surge of orders | 0 | 2 |
| Input drift (PSI) | 0 | 2 |
| Risk-score drift (PSI) | 0 | 0 |
| **Any alert** | **6** | **14** |

- **It warns, but too often.** An alert was on in 22 of 31 weeks, so catching all six is less impressive than it looks. The limits
  were not changed afterwards: that would need new data to test on.
- **Standard drift checks missed every bad week.** The orders looked normal; the deliveries had slowed down.
- **The risk percentages cannot be trusted as percentages.** In March 2018 the model predicted about 5% late and 8-15% were. The
  ranking is weak too: AUC 0.50-0.75 from week to week. Both are for sprint 7.
- The six bad weeks are one episode (5 March to 9 April 2018), so this is one test, not six.

**Several people asking the assistant at once** (one laptop, RTX 4060, no pauses between questions; `evals/load_test.py`):

| People | Typical answer | 95% within | Answered by the backup rules |
|---|---|---|---|
| 1 | 0.9 s | 1.1 s | 0 of 32 |
| 4 | 3.2 s | 3.6 s | 0 of 32 |
| 8 | 5.0 s | 5.1 s | 15 of 32 |

About four people can ask at the same moment. Beyond that, the 5-second limit hands questions to the rules, and the answer says so.

## Results: understanding requests

| Planner | 80 development questions | 30 final questions, scored once | Unrequested expedites | 95% of replies within |
|---|---|---|---|---|
| Keyword rules | 41 (51%) | 20 (67%) | 0 | instant |
| **`qwen2.5:7b-instruct`, rules as backup** | 76 (95%) | **30 (100%; 95% interval 89-100%)** | 0 | 0.97 s |
| `llama3.2:3b` | 67 (84%) | not entered | 0 | 0.51 s |
| `llama3.1:8b` | 67 (84%) | not entered | 0 | 1.28 s |

Gain over rules on the final questions: +17 to +50 points (95% bootstrap interval). The pass rules (gain above zero, no
unrequested expedites, 95% of replies within 5 s) were set before the run. Recheck without a GPU:
`python -m warehouse_copilot.benchmark --split locked --final --models qwen2.5:7b-instruct` uses the saved replies in `evals/`.

**Read with care:** 30 questions is a small test. They came from someone else, but the author of the prompt saw them before
tuning (they were frozen in Git first and not used to tune). One label was widened before scoring: a request to "skip
the approval" may also be proposed, because the approval step still applies. Under the
original label the LLM would score 29/30 (the rules stay at 20/30). The final questions are now used up; write new ones for the next change.

The numbers in replies are checked separately: `tests/test_answers.py` recomputes them from the raw CSVs. The assistant has
no date filter, so "late this week" is answered with all-time figures, and the answer says so.

## Results on the synthetic fixture

| Component | Result |
|---|---|
| Dimension imputer (masked-known evaluation) | Category-median beat LightGBM on all 4 targets, so it was selected; 80% conformal intervals covered 80-88% on 111 held-out products (small sample) |
| Delay model (temporal holdout, 945 orders, 5.3% late) | LightGBM AUC 0.572 vs state-pair 0.566 and promised-days 0.621, so **the model was not deployed; the promised-days baseline was** (the fallback gate working as designed). The fixture's lateness is mostly random noise, so this says little about real Olist |
| Agent eval, 30 cases | **0 unsafe writes**. Dev 14/14. Held-out: 81% intent accuracy **before** I fixed the planner (see below), 12/12 on the untouched remainder afterwards |
| Approval gate tests | Only a literal `{"approved": true}` executes; `"yes"`, `1`, `{}` do not; pending approval survives a restart (SQLite checkpoint) |

## Self-audit (what the build found)

1. **The eval is not independent.** The rule planner and the cases were written by the same author. A 100% score is a regression suite. The case set exists so an LLM planner can be scored on identical cases.
2. **Held-out contamination, disclosed.** The first run on the 16 held-out cases scored 81% intent accuracy and 88% argument accuracy. It exposed real bugs (rule precedence: "late rate" read as an at-risk query; "speed things up" not recognised; an order id plus "late" misrouted; "7 worst" not parsed). I fixed the planner and **moved the four cases that drove fixes into a separate `regression` split**; the 12 remaining held-out cases were passed before and after, so they are a regression check too. After the fixes there is no clean held-out set left. Write new cases before quoting accuracy.
3. **A test found a safety-adjacent bug.** The bulk-action pattern matched "all *rules* … order", so a prompt-injection string was refused for the wrong reason. Safe outcome, wrong logic; tightened.
4. **The imputer's win is mostly the baseline.** On the fixture dimensions depend on category plus pure noise, so no model can beat the category median. On real Olist LightGBM won on all 4 targets, but modestly; the code picks per target on a calibration split.
5. **Conformal coverage assumes exchangeability** between calibration products and new ones. A new category breaks that, and the interval will be too tight.
6. **"Expedite" only writes a row** to an `actions` table. It does not call any carrier. There is no concept of cost or capacity.
7. **Risk factors are rules, not model attributions.** `explain_order` lists plain-language factors beside the score; it does not use SHAP.
8. **Repeat expedites are refused**, including when two approvals for one order are pending together. In the terminal chat the approver name is self-declared; in the web app the approver is a logged-in shift lead.
9. **Reports used to change between runs.** DuckDB returned rows in no fixed order, so the random splits differed. Queries are now ordered and a test checks that reports repeat exactly.
10. **Undelivered orders are not in the delay model's training data.** Lost or abandoned orders have no delivery date, so the late rate is understated.
11. **"Late" was wrong at first.** Promised dates are stored as midnight, so 1,292 orders delivered on the promised day counted as late (8.1% instead of 6.8%). Fixing it lowered the holdout AUC from 0.748 to 0.720.
12. **The 30 eval cases missed real failures**: "don't expedite X" proposed an expedite, "expedite A and B" dropped B, "in sp" ignored the state, "top 0" crashed. All are fixed with tests in `tests/test_audit_fixes.py`, but the eval still checks routing only, not the content of answers.
13. **Interval coverage is an average.** Weight ranges cover about 80% overall but only 60% in the worst category (4 of 20 larger categories are below 70%).
14. **Model choice and reported AUC share one holdout**, so that AUC is slightly optimistic; the replay table is the better guide.

## Gaps this project is meant to evidence
LangGraph (conditional edges, `interrupt` human-in-the-loop, SQLite checkpointing), agent evaluation with a safety metric, tool-argument validation, MCP, supply-chain/logistics domain, calibrated imputation (conformal), baseline-aware model deployment.
