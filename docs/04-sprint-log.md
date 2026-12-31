# Sprint log

Sprints 1-4 were organised into sprints afterwards and entered Git as one baseline commit. From sprint 5, each sprint
was built on its own branch and merged through a pull request. The public repository was recreated on 31 December 2026, so
pull requests 1-5 named in the merge commits are not visible in it.

## Status on 31 December 2026

The code for sprints 1-6, 8 and 9 is on `main` and CI passes. Sprints 8 and 9 each have one step left.

Next, in this order:
1. Put the demo online with `render.yaml`, test it, and add the link to the README (closes sprint 9).
2. Run the user test with one to three people, using [the test sheet](05-user-test.md), and fix what stops them (closes sprint 8).
3. Plan sprint 7, including the risk percentages that are too low. This does not have to wait for the user test.

## Delivered

### Sprint 1: Foundation
Data pipeline, dimension and delay models, LangGraph agent with approval step, MCP server, 30-case eval.
**Result:** 33 tests passing, on synthetic data only.

### Sprint 2: Real data
Expedites saved to a file. Loaded Olist (99,441 orders), which exposed a crash the synthetic data had hidden. Added all
27 states, more open statuses and a data-driven "today".
**Result:** first real run; 38 tests.

### Sprint 3: Honest evaluation
Replay of past dates, a promised-time baseline, stalled orders separated, and reports made repeatable.
**Result:** replay showed the model is weaker in use than on the holdout; 47 tests.

### Sprint 4: Audit
13 main findings, 10 fixed. The largest: orders arriving on the promised day were counted as late.
**Result:** late rate corrected from 8.1% to 6.8%, holdout AUC from 0.748 to 0.720; 78 tests.
**Left open:** small eval set (sprint 6), uneven estimate ranges, model choice and score sharing one holdout (sprint 7).

### Sprint 5: Freelance pack and Git
Repository, CI on Python 3.11 and 3.12, and these documents.

### Sprint 6: LLM and evaluation
Three local models compared with the rules on 80 development questions; the best one scored once on 30 final questions.
Replies are also checked against the raw data.
**Result:** `qwen2.5:7b-instruct` 30/30 vs rules 20/30, under 1 second, no API cost; now the chat default. 100 tests.
**Changed from the plan:** LLM first with rules as backup, not rules first, because the rules can be confidently wrong.
**Left open:** small test set, no date filter.

## Built, one step left each

### Sprint 8: Client-ready app (moved ahead of sprint 7)
Web app with logins, two roles, order pages, assistant, approvals and an audit log. Moved forward because it fixes the
one-user limit and unverified approvers.
**Found on the way:** sharing one database connection made 44 of 120 parallel requests fail. Fixed; now 0 of 240.
Clicking through it in a real browser then found six faults, all fixed with tests. The worst: pressing Enter in the
approval note approved the order.
Rare questions then found confident wrong lists: "NOT late" listed late orders, and "SP and RJ" silently dropped RJ. The model
also unloaded after 5 idle minutes, so the next question fell back to the rules unannounced. All fixed with tests.
Checking the answers by hand found one more: "late orders" counted, and in 24 of 27 states listed, orders that were not late.
It now lists only late ones; 144 tests.
The benchmark is unchanged (76/80 and 30/30, from saved replies), so it does not measure these cases.
**Known limit:** the assistant is tested in English only; one Portuguese question was misread.
**Still to do:** watch one to three people use it without help.

### Sprint 9: Deploy and monitor (built before sprint 8's user test)
Docker image and compose file checked in CI, public demo mode, JSON logs with trace IDs, a `monitor` command and a load test.
**Result:** alerts caught all 6 bad weeks of 2018 but 14 of 31 weeks were false alerts; standard drift checks caught none.
Four people can ask the assistant at once; with 8, half the answers fall back to the rules. 155 tests.
**Found on the way:** if no orders at all arrived in time, the first version of the monitor raised no alert. Fixed.
The risk percentages are well below what happens. That goes to sprint 7.
**Still to do:** put the demo online. The Render settings are ready; it has not been deployed.

## Planned

| Sprint | Goal | Done when |
|---|---|---|
| 7. Better risk model | Seller history, distance, days since purchase; tuned on past data only | It beats the baselines on most replay dates, or we report that it does not |
| 10. Client integration | Mock warehouse system, second data format, runbook | A second dataset works without changing core code |
| 11. Portfolio launch | Case study, demo video, proposal template | Published and reviewed |
