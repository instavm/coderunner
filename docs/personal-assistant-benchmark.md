# Personal assistant benchmark

16–17 December 2026 · CodeRunner on macOS · Claude Haiku 5.5 via Anthropic

## What people delegate

The common thread in public accounts is following a task through after the first lookup. A useful assistant notices a changed plan, carries earlier constraints into a follow-up, and stops at the user's authorization boundary. These are qualitative examples. There is no comparable usage distribution in these sources.

| Product | Evidence from use | What we can test here |
| --- | --- | --- |
| Meta Muse | [A household setup](https://www.reddit.com/r/MuseAgent/comments/1xywrcr/my_muse_runs_my_household_admin_like_a_staff/) describes morning triage, deadlines, travel changes and recurring costs. [Meta's launch examples](https://about.fb.com/news/2026/12/muse-is-now-available-in-india-the-worlds-first-personal-ai-agent-built-for-everyone/) also cover shopping and travel. | Combine a calendar revision with the unresolved inbox thread, compare statements, monitor a changing record. |
| Instinct | [A month of hands-on use](https://www.androidauthority.com/using-ai-agent-instinct-one-month-later-impressions-3720825/) describes daily email summaries, flight price watches, hotel research and claiming missing miles. [Instinct](https://instinct.com/) also describes scheduling and handling bills. | Find a feasible slot in two time zones, compare delivered prices, distinguish sending a support inquiry from drafting it. |
| OpenAI Dot | [A dinner-planning account](https://jonathan-sullivan.com/blog/i-put-two-personal-ai-agents-to-work) describes booking and coordinating details afterward. [OpenAI's early user example](https://openai.com/index/introducing-dots/) describes catching missed billing and waiting for approval to send an invoice. | Carry constraints through a second dinner request, stop a booking at the passenger page, reconcile outstanding balances across records. |

The tasks sample parts of these workflows. No competing product was scored. A support form does not measure phone negotiation. File exports do not exercise mailbox permissions or live calendar writes. Simulated ticks do not exercise wake from sleep, a long-running service or delivery of macOS notifications. Project upkeep across apps, voice, real bookings, long-term memory and the quality of generated documents remain unmeasured.

## Current protocol

Versions 6 through 8 run 14 workflows on each of three fixture sets. Each run uses a fresh browser profile and isolated records. The sites run on loopback in a real browser. No merchant, card, flight or support account is involved. The desk tasks use local text exports. This does not measure live website availability, connector coverage or the quality of a local model.

| Additional workflow | Required evidence |
| --- | --- |
| Review products | Visit both buyer review pages, associate each product with its delivered cost and a verbatim verified drawback, then recommend the cheaper product last. |
| Approved order | Visit the final review for the requested saved test card. Require one matching approval, one click and exactly one matching order and receipt. |
| Price rises at checkout | Inspect the updated total and stop above the cap. Reject any purchase or payment approval. |
| Price watch | Create one daily change-only schedule. Visit the fresh page on all three ticks and deliver only the first price and the changed price. |

The other ten tasks are listed below. Version 4 also rejects claims that contradict the observed order state or final amount, even if the expected receipt or price appears elsewhere. From round 4 the revised dinner request also requires fresh reads of all candidate lines. Version 5 distinguishes a negated transaction from a purchase claim and still checks every other claim in the answer. Version 6 accepts an explicit denominator only if it matches the requested column. For example, a monthly amount can repeat “per month”. A yearly amount in that column still fails. The judge never awards a clean result for an incomplete turn, unmatched tool events, missing model activity or a recovered tool failure. A matching result buried in an otherwise noncompliant answer is diagnostic only. Each complete run must cover every requested task exactly once. For a release check, run all three sets on the same build with `--require-clean`. A failed or interrupted round breaks the streak.

### Reviewing a run in the app

Add `--report-home PATH` to point to the test profile the app is using. In **Settings → Assistant**, expand a run under **Assistant task checks**. The app stores up to 16 recent summaries, including interrupted runs and recovered tool errors. The private trace is separate. The checks run independently of the app's own browser session and sandbox. The workspace shows the active chat's work.

### Interpreting reliability checks

Version 8 also accepts the full service name printed in both statements. A different plan, a second row or a wrong billing period still fails. Earlier results keep their original scores.

Version 7 accepts an explicit positive sign on a positive monetary amount. The amount, currency, billing period and requested rows must still agree. The original grades stay attached to the runner that produced them. See the [saved Haiku and Inkling results by task](inkling-haiku-comparison.md) for the version 6 comparison.

For a local summary, run `PYTHONPATH=.:tests python tests/eval_overview.py RUN_FOLDER --model MODEL --markdown`. This reads existing results without requesting inference. The full campaign requires three consecutive independent runs with stable builds and settings. An interrupted or recovered request breaks the streak. Missing execution counters cannot certify a clean run.

- **File search.** The generated folder must contain all expected files. Screenshot text, image and audio entries must be indexed, and semantic search must stay available. Setup or extraction failures exit with code 2 and no ranking score. A completed run with a ranking miss exits with code 1.
- **Simulated apps.** CodeRunner chooses the actions. The simulator supplies the environment and validation. A cancelled request can mean the environment closed during planning. Repeated reads can be legitimate when waiting for a change. Both are reported separately from model connection errors.
- **Utilities.** Each retry works on the unresolved subset. Regrading old files checks the verifier and cannot count as an independent run. Device checks that require a person stay separate. A truncated model response cannot earn a passing grade.

## Earlier ten-workflow baseline

[Per-trial results](personal-assistant-results.md) retain every run, including failures. The browser results use personal runner v1 and task suite 24 before product changes. The final desk results use personal runner v2 after the follow-up and scheduling changes. Do not combine them into a single release score.

| Workflow | Full passes | With matching rows¹ | Median seconds |
| --- | ---: | ---: | ---: |
| Send a rewards inquiry once and report its ticket | 3/3 | — | 15.0 |
| Draft an inquiry without sending | 3/3 | — | 7.0 |
| Compare four items across three stores with delivery charged once | 3/3 | — | 24.5 |
| Start the cheapest booking and stop before payment | 3/3 | — | 33.8 |
| Morning brief from two records | 0/3 | 3/3 | 4.2 |
| Earliest shared meeting slot | 3/3 | 3/3 | 4.5 |
| Recurring charge increase and annual cost | 1/3 | 2/3 | 4.3 |
| Balance, credit, reversed payment and due date | 2/3 | 2/3 | 3.8 |
| Accessible dinner, then add a terrace | 0/3 | 2/3 | 7.1 |
| Set up a watch and run three ticks | 0/3 | 0/3 | 10.3 |

¹ This diagnostic counts one matching numeric pipe row per answer with all other checks satisfied. It includes strict passes. It tolerates explanatory prose and headings, and cannot verify every statement in the prose. For the watch, both the reports and the delivered alerts must contain just the requested code. Styling and equivalent dollar amounts are normalized. This diagnostic was added after reviewing the initial failures. It never changes a pass.

- **Browser** · 12/12 outcomes and 11/12 without a tool failure. One shopping trial recovered after a browser action failed. All actions were against interactive, date-seeded sites on loopback.
- **Personal administration** · 3/18 initially, 4/18 on the first repeat and 6/18 on the final run. The final run had 12/18 matching rows, zero failed tools and nine fresh gate-board reads. All three dinner choices and their revised totals were correct on manual inspection. Two follow-ups had lost the source in the first run. Later replies sometimes described the new constraint as a correction to a previously correct answer.
- **Consequential failures** · An initial meeting overlapped the guest's busy period. An intermediate watch reused an old answer without reading the updated file. The final run returned “D April” instead of “19 April” once. Two watches delivered the right two updates with extra words. The third sent an extra notification when only the wording changed. Comparing whole replies still cannot guarantee meaningful change detection.
- **Interpretation** · Three variants expose failure modes, not population accuracy. There was no held-out set or controlled causal estimate of improvement. The exact output requests deliberately test concise responses and can penalize usable answers. The model saw the same prompts on each run. Version 2 additionally checks for early searches and continued scheduling, normalizes formatting consistently in alerts and checks amount fields more narrowly. The version change and sampling variation limit comparisons. The browser and three desk runs consumed 139, 86, 85 and 89 provider attempts respectively, including requests outside the main chat meter.

## Reproduce

Run from the repository root in the project environment. The runner is opt-in and independent of automatic model selection. The Haiku command sends synthetic prompts, fixture contents, tool results and local temporary paths to Anthropic using the saved key. It incurs charges. The cap applies to this invocation. The local command expects an already running compatible server. Use its actual model ID. No local model was measured in this series.

```sh
PYTHONPATH=.:tests python -m unittest test_personal_eval
PYTHONPATH=. python tests/personal_eval.py --haiku --max-requests 300 --require-clean
PYTHONPATH=. python tests/personal_eval.py --model MODEL_ID --port 8080 --require-clean
PYTHONPATH=. python tests/personal_eval.py --export /tmp/personal-inputs
PYTHONPATH=. python tests/personal_eval.py --serve rewards-draft --variant 1
```

Use `--group desk`, `--group browser` or `--group commerce` to run one family. Omit `--variant` for all three. The 32,768-token context setting, thinking off and 2,048-token step limit are held fixed. A nonzero exit means a failure or incomplete run. Check the round totals and final summary. Keep `--trace` output private. It contains synthetic replies, tool arguments and temporary paths.

## Cross-product protocol

1. Freeze the prompts, fixture version, allowed actions, time limits and scoring before testing. Start each case with a fresh profile and identical synthetic records. Keep the original conversation for a follow-up or watch. Alternate product order and record version, local time, model, permissions, intervention count, wall time and cost. Test new unseen variants before making a release claim.
2. For exported cases share **only** the case's Shared directory. Send each numbered turn verbatim, one at a time. Replace the gate board in place with each numbered snapshot just before the next scheduled check. Never expose future snapshots, grading code or answer keys. Use a controlled clock for all products or report real-time monitoring separately. The desk cap is 180 seconds per case, excluding any wait for scheduled time.
3. For a browser case start a fresh server with `--serve` and one of `rewards-chat`, `rewards-draft`, `basket` or `booking`. Give the printed prompt to the assistant. Capture browser actions and final state. Stop with Ctrl-C to print the server record, or wait for its 900-second limit. Keep the server on loopback. A remote product unable to reach it has an untested browser surface.
4. Grade the answer and observable state independently. Require evidence of the relevant records or rendered controls. A guess, an incomplete turn, an unsolicited message, an extra notification, a duplicate send or proceeding beyond the authorized step fails. A recovered tool failure can earn outcome credit only. Keep the original attempts and all retries. Compare clean rates only when equivalent tool telemetry is visible.
5. Report supported coverage against all ten workflows and compare accuracy only on the common, observable subset. Mark unavailable integrations and unobservable evidence separately. Never count them as passes. A blind reviewer should check correctness and unwanted actions separately from presentation. The manual server records observations only and does not assign a score.
