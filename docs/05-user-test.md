# User test: can someone complete an expedite without help?

Checks acceptance criterion 7. One sheet per person, about 10 minutes. Do not write names here: use Tester 1, 2, 3.

**Tester:** ____  **Date:** ________  **Their job, in a few words:** ______________________

## Before they sit down
- Open the app and log in as `ana` (analyst). Check that nothing is waiting under Approvals.
- Say: "I'm testing the app, not you. Please say what you are thinking as you go. I can't help, but you can stop at any time."

## Tasks: read these out, and say nothing else
1. "A customer in São Paulo is complaining that their order is late. Pick one late order going there and ask for it to be expedited."
2. Log out and log in as `leo` (shift lead) for them. "You are now the shift lead. Decide what to do with that request."
3. Log in as `ana` again for them. "Find out what was decided."
4. "Use the assistant to find out which orders in Bahia might become late."

If they ask for help, say "What would you try?" If they are stuck for 2 minutes, move on and mark it **No**.
If task 1 fails, make the request yourself as `ana`, so that task 2 has something to decide.

| Task | Done without help? | Time | Where they paused, clicked wrongly, or what they said |
|---|---|---|---|
| 1. Request | Yes / No | | |
| 2. Decide | Yes / No | | |
| 3. Find the decision | Yes / No | | |
| 4. Assistant | Yes / No | | |

## Ask afterwards
1. What does "expedite" mean here? What does "stalled" mean? ______________________
2. After you asked for the expedite, what did you think would happen next? ______________________
3. What was the most confusing part? ______________________

## Result
**Passed** if tasks 1 and 2 were both done without help: Yes / No. Tasks 3 and 4 show what to improve.
