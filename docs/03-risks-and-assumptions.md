# Risks and assumptions

| Risk | Why it matters | What we do |
|---|---|---|
| **The model adds little.** Holdout AUC 0.720 vs 0.682 for "shortest promise first"; 0.60-0.71 in replay, where a simple baseline won on 2 of 4 dates | Overselling it would lose the client's trust | Fall back to the better baseline automatically; quote the replay figures; improve in sprint 7 |
| **Data licence.** Olist is reported as CC BY-NC-SA 4.0, not yet confirmed on Kaggle | Non-commercial terms would rule out paid use | Never commit the data; use a client's own data for paid work |
| **Old data (2016-2018)** | Patterns may not hold today | Retrain and re-test on current data before real use |
| **Requests can be misread** | The wrong order could be proposed | Approval shows the full order ID; negated, bulk and multi-order requests are blocked; the answer names any part of a question it could not use |
| **Terminal chat approver names are not verified** | That record is weak evidence | Use the web app, which has logins and roles; keep the chat for development |
| **LLM tested on few questions, one laptop** | Real staff may phrase things differently | Collect real messages in a pilot and re-test; rules take over if the model is unavailable |
| **Model licence not checked** | It may limit commercial use | Check the licence of the exact model before paid work |
| **No date filter** | "Late this week" gets all-time figures | The answer says so; add a filter if the client needs it |
| **The web app runs on one computer without HTTPS** | Passwords would be exposed on a network | It accepts local connections only, unless started with `--https` behind an HTTPS proxy |
| **One GPU answers one assistant question at a time** | Busy teams would wait | Other pages are unaffected. Measured: 4 people at once is fine; with 8, half the answers come from the backup rules, and say so |
| **Risk percentages are too low.** In March 2018 about 5% were predicted late and 8-15% were | Staff may trust a number that is wrong | `monitor` reports it; use the order of the list, not the percentage; recalibrate in sprint 7 |
| **Monitoring alerts are often false** (14 of 31 weeks in 2018) | People stop reading them | An alert only asks someone to look; test new limits on a client's own data |
| **Abandoned orders have no delivery date** | The late rate is understated | Stated in the README; revisit in sprint 7 |

## Assumptions
- "Late" means delivered after the promised calendar day.
- Orders more than 60 days past their promise are stalled cases, counted but not listed. A client should confirm this cutoff.
- Olist has no cancellation date, so replays keep the final cancelled status. This is the one known piece of hindsight.
