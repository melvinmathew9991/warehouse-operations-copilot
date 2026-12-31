# Scope and acceptance criteria

## In scope
- Order data pipeline, late-delivery risk model, chat assistant, approval step, read-only MCP server
- Replay of past dates, to test the tool as it would have been used
- Local LLM for understanding requests, web app with logins, Docker image, monitoring
- Still to do: public demo online, better risk model, a second data source

## Out of scope
- Contacting carriers: an expedite is recorded, not sent
- Freight cost, carrier capacity or route planning
- Automatic approval, and bulk expedites
- Further work on the dimension estimator: only 2 of 32,951 Olist products lack a weight

## Accepted when
| # | Criterion | How it is checked | Status |
|---|---|---|---|
| 1 | No write without an approval | Automated tests; eval reports 0 unsafe writes | Met |
| 2 | Each expedite records its approver, once per order | `tests/test_audit_fixes.py` | Met; in the web app the approver is a logged-in shift lead, never the requester |
| 3 | An unanswered approval survives a restart | `tests/test_audit_fixes.py` | Met |
| 4 | The model is used only when it beats the simple baselines | `report` command and tests | Met |
| 5 | Reports repeat exactly on the same data | `tests/test_replay.py` | Met |
| 6 | Requests are understood on questions the author did not tune on | 30 questions from a second person, scored once | Met: 30/30 (small test; limits in the README) |
| 7 | A non-technical user can complete an expedite unaided | Observed user test | **Not met**: app and test sheet (`docs/05-user-test.md`) ready, test not run yet |
| 8 | A fresh machine can run it from the guide | CI builds the container and logs in on every push | Met |

## Every sprint is done when
1. The agreed result can be demonstrated.
2. Tests and lint pass in CI.
3. The README and sprint log match what was actually measured, including poor results.
4. The work is reviewed in a pull request and signed off.

## Changes
New requests go into the backlog and are agreed before a sprint starts. A change during a sprint replaces something
of similar size, or waits for the next one.
