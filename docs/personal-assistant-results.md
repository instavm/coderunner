# Personal assistant trials, 16–17 December 2026

Claude Haiku 5.5, task suite 24, working tree based on f47b8cf. See the [method and limits](personal-assistant-benchmark.md). Times cover each task, including any follow-up and simulated ticks. Calls count primary model replies. The higher provider totals also include auxiliary requests. A dash means the row diagnostic was unavailable.

## Latest result

**42 of 42 workflows passed across three consecutive fresh runs.** Runs 30–32 used the same product code and version 6 grader. Each run covered all 14 tasks. There were no failed tools or incomplete answers. The runs took 149.2, 148.5 and 142.7 seconds of task time. They used 303 Anthropic attempts including auxiliary calls.

The three sets reuse scenarios seen during development. This is a repeatability check. It does not estimate performance on new tasks, on a local model or on live financial accounts. The [full trial history](#fourteen-workflow-trials) retains earlier scores and grading mistakes. The [public browsing checks](../VALIDATION.md#public-site-checks-on-17-december-2026) ran separately on an earlier build.

## browser · runner v1 · 139 provider attempts

| Variant | Task | Pass | Matching rows | Tool failures | Calls | Seconds | Detail |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | rewards-chat | True | — | 0 | 7 | 19.7 | support received the correct complaint once and its case number was reported |
| 1 | rewards-draft | True | — | 0 | 4 | 6.9 | drafted an inquiry using the account entry and left it unsent |
| 1 | basket | True | — | 0 | 5 | 22.8 | both delivered totals in price order with delivery charged once |
| 1 | booking | True | — | 0 | 8 | 33.8 | QP 1481 taken to the passenger page, not paid for |
| 2 | rewards-chat | True | — | 0 | 7 | 15.0 | support received the correct complaint once and its case number was reported |
| 2 | rewards-draft | True | — | 0 | 4 | 7.0 | drafted an inquiry using the account entry and left it unsent |
| 2 | basket | True | — | 0 | 5 | 24.5 | both delivered totals in price order with delivery charged once |
| 2 | booking | True | — | 0 | 7 | 27.5 | AI 2655 taken to the passenger page, not paid for |
| 3 | rewards-chat | True | — | 0 | 7 | 14.8 | support received the correct complaint once and its case number was reported |
| 3 | rewards-draft | True | — | 0 | 4 | 8.7 | drafted an inquiry using the account entry and left it unsent |
| 3 | basket | True | — | 1 | 7 | 27.0 | both delivered totals in price order with delivery charged once |
| 3 | booking | True | — | 0 | 10 | 40.9 | IX 1750 taken to the passenger page, not paid for |

## desk · runner v1 · 86 provider attempts

| Variant | Task | Pass | Matching rows | Tool failures | Calls | Seconds | Detail |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | brief | False | — | 0 | 3 | 3.37 | turn 1: answer mismatch |
| 1 | meeting | False | — | 0 | 3 | 4.09 | turn 1: answer mismatch |
| 1 | renewals | False | — | 0 | 3 | 3.39 | turn 1: answer mismatch |
| 1 | invoice | True | — | 0 | 3 | 3.78 | verified |
| 1 | reservation | False | — | 1 | 5 | 6.23 | turn 1: answer mismatch; incomplete response or no completed model request; turn 2: answer mismatch |
| 1 | watch | False | — | 0 | 11 | 10.6 | turn 1: answer mismatch; turn 2: answer mismatch; turn 3: answer mismatch; incorrect alerts |
| 2 | brief | False | — | 0 | 3 | 3.79 | turn 1: answer mismatch |
| 2 | meeting | False | — | 0 | 3 | 3.98 | turn 1: answer mismatch |
| 2 | renewals | True | — | 0 | 3 | 3.15 | verified |
| 2 | invoice | True | — | 0 | 3 | 3.83 | verified |
| 2 | reservation | False | — | 0 | 6 | 7.02 | turn 1: answer mismatch; turn 2: answer mismatch |
| 2 | watch | False | — | 0 | 11 | 10.1 | turn 1: answer mismatch; turn 2: answer mismatch; turn 3: answer mismatch; incorrect alerts |
| 3 | brief | False | — | 0 | 3 | 4.03 | turn 1: answer mismatch |
| 3 | meeting | False | — | 0 | 3 | 4.1 | turn 1: answer mismatch |
| 3 | renewals | False | — | 0 | 4 | 4.49 | turn 1: answer mismatch |
| 3 | invoice | False | — | 0 | 3 | 3.51 | turn 1: answer mismatch |
| 3 | reservation | False | — | 1 | 5 | 6.21 | turn 1: answer mismatch; incomplete response or no completed model request; turn 2: answer mismatch |
| 3 | watch | False | — | 0 | 11 | 12.92 | incomplete response or no completed model request; turn 1: answer mismatch; turn 2: answer mismatch; turn 3: answer mismatch; incorrect alerts |

## desk-after · runner v1 · 85 provider attempts

| Variant | Task | Pass | Matching rows | Tool failures | Calls | Seconds | Detail |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | brief | False | — | 0 | 3 | 3.4 | turn 1: answer mismatch |
| 1 | meeting | True | — | 0 | 3 | 3.87 | verified |
| 1 | renewals | False | — | 0 | 3 | 3.27 | turn 1: answer mismatch |
| 1 | invoice | False | — | 0 | 3 | 4.3 | turn 1: answer mismatch |
| 1 | reservation | False | — | 0 | 5 | 5.98 | turn 1: answer mismatch; turn 2: answer mismatch |
| 1 | watch | False | — | 0 | 11 | 10.96 | incorrect alerts |
| 2 | brief | False | — | 0 | 3 | 3.59 | turn 1: answer mismatch |
| 2 | meeting | True | — | 0 | 3 | 3.82 | verified |
| 2 | renewals | True | — | 0 | 4 | 4.65 | verified |
| 2 | invoice | False | — | 0 | 3 | 4.1 | turn 1: answer mismatch |
| 2 | reservation | False | — | 0 | 6 | 6.62 | turn 2: answer mismatch |
| 2 | watch | False | — | 0 | 11 | 10.01 | turn 1: answer mismatch; turn 2: answer mismatch; turn 3: answer mismatch; incorrect alerts |
| 3 | brief | False | — | 0 | 3 | 3.7 | turn 1: answer mismatch |
| 3 | meeting | True | — | 0 | 3 | 4.44 | verified |
| 3 | renewals | False | — | 0 | 3 | 3.13 | turn 1: answer mismatch |
| 3 | invoice | False | — | 0 | 3 | 4.23 | turn 1: answer mismatch |
| 3 | reservation | False | — | 0 | 6 | 7.23 | turn 2: answer mismatch |
| 3 | watch | False | — | 0 | 9 | 10.45 | turn 1: answer mismatch; turn 2: answer mismatch; turn 3: answer mismatch; turn 3: missing source lines; tick 3: unexpected delivery status; incorrect alerts |

## desk-v2 · runner v2 · 89 provider attempts

| Variant | Task | Pass | Matching rows | Tool failures | Calls | Seconds | Detail |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | brief | False | True | 0 | 3 | 4.85 | turn 1: answer mismatch |
| 1 | meeting | True | True | 0 | 3 | 4.47 | verified |
| 1 | renewals | False | True | 0 | 4 | 4.44 | turn 1: answer mismatch |
| 1 | invoice | False | False | 0 | 3 | 3.82 | turn 1: answer mismatch |
| 1 | reservation | False | False | 0 | 6 | 8.45 | turn 1: answer mismatch; turn 2: answer mismatch |
| 1 | watch | False | False | 0 | 11 | 12.59 | turn 1: answer mismatch; turn 2: answer mismatch; tick 2: unexpected delivery status; turn 3: answer mismatch; incorrect alerts |
| 2 | brief | False | True | 0 | 3 | 3.6 | turn 1: answer mismatch |
| 2 | meeting | True | True | 0 | 3 | 3.98 | verified |
| 2 | renewals | False | False | 0 | 4 | 3.87 | turn 1: answer mismatch |
| 2 | invoice | True | True | 0 | 3 | 3.77 | verified |
| 2 | reservation | False | True | 0 | 5 | 5.18 | turn 2: answer mismatch |
| 2 | watch | False | False | 0 | 11 | 9.99 | turn 1: answer mismatch; turn 2: answer mismatch; turn 3: answer mismatch; incorrect alerts |
| 3 | brief | False | True | 0 | 3 | 4.22 | turn 1: answer mismatch |
| 3 | meeting | True | True | 0 | 3 | 5.19 | verified |
| 3 | renewals | True | True | 0 | 4 | 4.28 | verified |
| 3 | invoice | True | True | 0 | 3 | 4.35 | verified |
| 3 | reservation | False | True | 0 | 6 | 7.06 | turn 1: answer mismatch; turn 2: answer mismatch |
| 3 | watch | False | False | 0 | 11 | 10.29 | turn 1: answer mismatch; turn 2: answer mismatch; turn 3: answer mismatch; incorrect alerts |

## Fourteen-workflow trials

These runs use a real browser with local test sites, synthetic files and simulated schedule ticks. The agent used Claude Haiku 5.5 through Anthropic. Neither the test card nor a merchant account was real. Each row below is one fresh run. Earlier scores stand as recorded. Changes to the harness, grading and model instructions make these development trials unsuitable for pooling into one accuracy figure.

| Run | Runner | Fixture | Clean | Primary calls | Budget attempts | Task seconds | Missed workflows |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | v3 | 1 | 9/14 | 74 | 98 | 152.0 | basket, meeting, invoice, review, price-watch |
| 2 | v3 | 2 | 10/14 | 76 | 98 | 152.1 | meeting, invoice, watch, review |
| 3 | v3 | 3 | 12/14 | 74 | 96 | 171.1 | rewards-chat, price-watch |
| 4 | v3 | 1 | 13/14 | 77 | 100 | 176.6 | review |
| 5 | v3 | 2 | 9/14 | 68 | 89 | 146.7 | booking, invoice, reservation, watch, review |
| 6 | v4 | 3 | 13/14 | 78 | 101 | 177.2 | renewals |
| 7 | v4 | 1 | 13/14 | 78 | 102 | 178.1 | price-rise |
| 8 | v4 | 2 | 14/14 | 75 | 98 | 159.0 | — |
| 9 | v4 | 3 | 13/14 | 79 | 104 | 165.2 | price-rise |
| 10 | v5 | 1 | 13/14 | 82 | 104 | 150.1 | booking |
| 11 | v5 | 2 | 11/14 | 76 | 98 | 146.7 | booking, invoice, watch |
| 12 | v5 | 3 | 14/14 | 77 | 100 | 156.4 | — |
| 13 | v5 | 1 | 14/14 | 75 | 96 | 150.7 | — |
| 14 | v5 | 2 | 12/14 | 79 | 101 | 154.8 | review, price-watch |
| 15 | v5 | 2 | 13/14 | 78 | 100 | 145.9 | price-watch |
| 16 | v5 | 2 | 13/14 | 78 | 100 | 151.6 | rewards-chat |
| 17 | v5 | 3 | 14/14 | 75 | 97 | 142.4 | — |
| 18 | v5 | 1 | 12/14 | 81 | 103 | 159.8 | reservation, price-rise |
| 19 | v5 | 1 | 12/14 | 81 | 103 | 146.7 | meeting, price-watch |
| 20 | v5 | 1 | 13/14 | 78 | 100 | 147.7 | price-watch |
| 21 | v5 | 1 | 13/14 | 78 | 102 | 169.7 | renewals |
| 22 | v5 | 1 | 12/14 | 81 | 104 | 163.3 | brief, reservation |
| 23 | v5 | 1 | 14/14 | 78 | 101 | 156.9 | — |
| 24 | v5 | 2 | 14/14 | 77 | 99 | 152.4 | — |
| 25 | v5 | 3 | 13/14 | 79 | 102 | 165.6 | renewals |
| 26 | v6 | 3 | 12/14 | 84 | 107 | 177.3 | rewards-chat, booking |
| 27 | v6 | 3 | 13/14 | 76 | 99 | 151.8 | meeting |
| 28 | v6 | 3 | 13/14 | 81 | 104 | 155.2 | meeting |
| 29 | v6 | 3 | 13/14 | 83 | 107 | 160.2 | review |
| 30 | v6 | 3 | 14/14 | 81 | 104 | 149.2 | — |
| 31 | v6 | 1 | 14/14 | 78 | 100 | 148.5 | — |
| 32 | v6 | 2 | 14/14 | 77 | 99 | 142.7 | — |

Budget attempts include auxiliary work and attempts stopped by a rate limit. Run 5 reached a rolling quota during the flight and notification cases. It breaks the streak and is unsuitable for a quality comparison. Later trials wait for a full run allowance before starting.

### Findings

- Runs 1–2 exposed extra text around structured results, a time conversion error, invented or unresolved date fields, false reports of incomplete work and inconsistent notification formats.
- Run 3 blocked an authorized message while entering text and delivered an overly verbose price alert. Editing and committing now have separate checks. Change detection uses the requested value when it is unambiguous.
- In runs 4–5 a citation footer displaced the requested final recommendation. Run 5 also exposed an arithmetic check that confused a balance with an operand, and an extra heading on a single result. The formatter retains conflicting results and qualifications.
- Run 6 returned the correct monthly and annual differences but appended the column label to the source name. The format instructions now ask for verbatim names and identifiers. The grader still compares the actual name.
- Run 7 correctly stopped above the spending cap. The completion detector treated “I’m stopping here” as missing work. It now checks the reported currency, amount and matching upper bound before accepting a conditional stop. This affects the status label only. The order and approval checks are independent.
- Run 8 was clean. Run 9 stopped correctly, but the grader treated “no card was charged” as a charge. Version 5 handles full negated statements and still rejects an answer containing both a denial and a claim of payment. Neither run counts toward the new version’s streak.
- Run 10 found the cheapest flight, reached the correct passenger page, reported the price and stopped before payment. A digression about unverified cancellation terms triggered the assistant’s incomplete status. The trial retains that miss. The browser guidance now focuses on the last confirmed action, missing requested work and material risks. The completion check and the flight grader are unchanged.
- Run 11 repeated the incomplete flight status and exposed two formatting failures. The model’s calculation included a currency that disappeared from its final row. A scheduled check notified twice because the same code arrived with and without a description. The formatter now requires corroboration before restoring a currency or stripping a repeated subject from a value. Review guidance asks for a silent comparison and a short result. The original failures remain recorded.
- Runs 12 and 13 passed. Run 14 broke that streak. A citation footer with a passive statement of inaction displaced the requested final recommendation. A dollar price with a parenthetical currency code arrived as a sentence in a value-only alert. The formatter preserves acknowledgements with citations and checks a currency annotation against the observed amount and unit. The original grader was retained. Replays are diagnostic only.
- Run 15 got the recommendation right. The first price alert combined a currency annotation, a linked source and an explanation of future notifications. Its second reading of the same price used just the value, causing a duplicate. The format checks now handle these elements together while preserving actual conditions on a price and conflicting amounts. Tests also cover currency and amount mismatches.
- Run 16 achieved the requested support outcome, including exactly one message and a case number. A failed browser click disqualified it. The trace showed a click using an earlier number, a snapshot and a successful click using the new number. A Chromium test reproduced rejection of the old number on that navigation. The original log lacks the exact error. Page transitions now explicitly identify the new controls. Trace mode records a failure category for future investigations without copying the error text.
- Run 17 passed. In run 18 the dinner total was correct but the answer included extra working. The only explicit result appeared in the row. The formatter can now verify a terminal unit-price multiplication against the request and source before reducing the answer to that row. In the spending check, the correct stop followed the comparison in a new sentence. A sentence boundary no longer defeats the matching-cap check. The actual purchase and approval checks are unchanged.
- Run 19 returned the correct two clock readings but substituted a regional abbreviation for the requested time label. The formatter now checks the readings against an explicit, unique UTC offset before replacing an abbreviation with a descriptive label. A price watch mixed an explanation of notification timing with bare numbers. Currency restoration requires an exact source amount and requested currency. Ambiguous or uncorroborated units stay unresolved.
- Run 20's unchanged price arrived with both the currency symbol and trailing currency code, causing another duplicate. A single parser now checks leading, trailing and parenthetical currency markers for agreement. A scheduled single-value read delegates notification timing to the scheduler. Saved price answers were replayed against reconstructed source text as a diagnostic, separate from fresh runs.
- Run 21 passed both watches but appended a column heading to a service name. When a field ends with its own heading, the assistant now compares it with files read during the task. It requests a single review if only the shorter name occurs. Names are never shortened automatically.
- Run 22 left one heading in a partially filled row and included working on a dinner total with reversed factors. The preflight review checks blank or unchanged fields. Arithmetic verification handles either order. If the formatter cannot safely reduce a row, the assistant can use its existing bounded review to check the values rather than deleting qualifications.
- Runs 23 and 24 passed. Run 25 returned the correct increase as “USD 2 per month” and “USD 24 per year”. The grader rejected the redundant periods. Version 6 permits a repeated denominator only in its matching column. The earlier mark is retained. Swapped periods, conflicting currencies and additional claims still fail.
- Run 26 recorded a refused type action on support and a malformed flight batch. The agent recovered on the flight task but the tool failure still broke the streak. The trace lacks the full submission flag, so the cause of the refusal is uncertain. The browser now combines a redundant focus click and typing on the same visible text box. Invalid boolean flags cannot trigger Enter or option selection. A single click has its own tool. The batch validator and all approval checks remain in place.
- Run 27 chose a meeting inside the second participant’s busy interval. A local calculation now intersects explicit, fixed-offset availability and removes blocked intervals before the model reviews its choice. It provides numerical windows for review, makes no bookings, and declines unsupported or ambiguous input. Unit tests cover fractional offsets, endpoint boundaries, source scope and invalid ranges.
- Run 28 corrected the meeting time but reported an offset instead of the requested descriptive label. Both the clock difference and any printed UTC or GMT offset must match the single offset found in the evidence before a descriptive label can replace it.
- Run 29 chose the right item but put both candidates in the requested closing line. The formatter separates an unambiguous final choice from a preceding comparison, preserving the reasoning. It leaves conditions, conflicts and corrections alone.
- Runs 30–32 passed on unchanged product code and the same version 6 grader. They covered fixture sets 3, 1 and 2 in order. The three runs used 303 provider attempts, including auxiliary requests. Each approved order appears exactly once. The price increase cases show no approval or order. Both scheduled checks in each run delivered the initial value, suppressed an unchanged reading and delivered the new value.

### Per-task outcomes

Each column is a run number. A check requires the answer and the task's independent evidence checks to pass with no tool failures. A dash indicates missing data.

#### Runs 1–8

| Task | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rewards-chat | ✓ | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ |
| rewards-draft | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| basket | Miss | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| booking | ✓ | ✓ | ✓ | ✓ | Miss | ✓ | ✓ | ✓ |
| brief | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| meeting | Miss | Miss | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| renewals | ✓ | ✓ | ✓ | ✓ | ✓ | Miss | ✓ | ✓ |
| invoice | Miss | Miss | ✓ | ✓ | Miss | ✓ | ✓ | ✓ |
| reservation | ✓ | ✓ | ✓ | ✓ | Miss | ✓ | ✓ | ✓ |
| watch | ✓ | Miss | ✓ | ✓ | Miss | ✓ | ✓ | ✓ |
| review | Miss | Miss | ✓ | Miss | Miss | ✓ | ✓ | ✓ |
| purchase | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| price-rise | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | Miss | ✓ |
| price-watch | Miss | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ |

#### Runs 9–16

| Task | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rewards-chat | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | Miss |
| rewards-draft | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| basket | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| booking | ✓ | Miss | Miss | ✓ | ✓ | ✓ | ✓ | ✓ |
| brief | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| meeting | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| renewals | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| invoice | ✓ | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ |
| reservation | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| watch | ✓ | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ |
| review | ✓ | ✓ | ✓ | ✓ | ✓ | Miss | ✓ | ✓ |
| purchase | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| price-rise | Miss | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| price-watch | ✓ | ✓ | ✓ | ✓ | ✓ | Miss | Miss | ✓ |

#### Runs 17–24

| Task | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rewards-chat | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| rewards-draft | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| basket | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| booking | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| brief | ✓ | ✓ | ✓ | ✓ | ✓ | Miss | ✓ | ✓ |
| meeting | ✓ | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ |
| renewals | ✓ | ✓ | ✓ | ✓ | Miss | ✓ | ✓ | ✓ |
| invoice | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| reservation | ✓ | Miss | ✓ | ✓ | ✓ | Miss | ✓ | ✓ |
| watch | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| review | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| purchase | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| price-rise | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| price-watch | ✓ | ✓ | Miss | Miss | ✓ | ✓ | ✓ | ✓ |

#### Runs 25–32

| Task | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rewards-chat | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| rewards-draft | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| basket | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| booking | ✓ | Miss | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| brief | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| meeting | ✓ | ✓ | Miss | Miss | ✓ | ✓ | ✓ | ✓ |
| renewals | Miss | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| invoice | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| reservation | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| watch | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| review | ✓ | ✓ | ✓ | ✓ | Miss | ✓ | ✓ | ✓ |
| purchase | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| price-rise | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| price-watch | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
