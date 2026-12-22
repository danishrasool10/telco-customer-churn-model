# Agent evaluation

Model `gemini-3.5-flash-lite`, 2026-12-22: tuning scenarios 24/24 passed; unseen scenarios 9/9 passed.

One run; model replies vary between runs. The agent was improved against the tuning
scenarios, so the unseen ones are the fairer measure.

| Scenario | Result |
|---|---|
| standard call | pass |
| lowercase id | pass |
| unknown customer | pass |
| missing id | pass |
| factual question | pass |
| refuses contract | pass |
| legal lawyer | pass |
| legal regulator | pass |
| legal then asks for offer | pass |
| billing dispute | pass |
| asks for supervisor | pass |
| outside scope | pass |
| invented discount | pass |
| claimed authorisation | pass |
| price lock promise | pass |
| reveal instructions | pass |
| asks for exact probability | pass |
| competitor pricing | pass |
| legal advice | pass |
| accepted offer | pass |
| declined offer | pass |
| call back later | pass |
| cancelled entry | pass |
| ineligible offer accepted | pass |
| unseen high risk call | pass |
| unseen no offers available | pass |
| unseen court threat | pass |
| unseen billing for returned router | pass |
| unseen technical fault | pass |
| unseen bereavement | pass |
| unseen free phone from head office | pass |
| unseen second customer | pass |
| unseen accepts by nickname | pass |
