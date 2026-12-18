# Branch validation and limits

## Local assistant measurements

When `agent.transcript` is enabled, new debug logs record message roles, lengths, part counts
and registered tool names. They omit message bodies, recalled memories and tool arguments.
Older transcripts may still contain private text. Keep them out of benchmark reports.

The [personal assistant benchmark](docs/personal-assistant-benchmark.md) covers fourteen workflows,
including follow-ups, scheduled changes, review checks and synthetic checkout boundaries. It reports exact compliance
and recovered tool failures separately. It does not contribute to automatic model selection.

For the desktop workspace, run `tests/live_sandbox_check.py --events NEW_FILE` against an existing
local sandbox with `PYTHONPATH=.:tests`. Use the installation’s `CODERUNNER_HOME`. The scripted agent
checks a failed assertion, a file edit, a successful retry, independent verification and cleanup.
Set `CODERUNNER_TEST_SANDBOX_EVENTS` to the resulting file when running
`Electron tests/js/app_ui_check.js OUT_DIR`. This replays real commands in a controlled renderer.
It does not test a live desktop stream or make a provider call.

For the live stream, run `Electron tests/js/live_screen_check.js` with the same installation’s
`CODERUNNER_HOME` and a running desktop. It loads this checkout’s UI against an authenticated
loopback screen relay and checks for a connected, visible canvas. Other application data is
synthetic. No screenshot or conversation is recorded.

If the VM desktop is already running and the daemon is offline, run
`PYTHONPATH=.:tests python tests/live_screen_relay.py` on Mac. This starts
only the checkout’s authenticated screen routes on a temporary loopback
port. It uses an isolated profile and the VM’s live screen. It cannot
verify a separately installed daemon.

### Offline file recovery

Run `CODERUNNER_TEST_UTILITY_VM=1 python -m unittest discover -s tests -p test_utility_session.py`
on a Mac with the utility image and Apple container runtime installed. The scripted
model exercises a missing dependency, inspection, PDF creation and rejection of
a damaged PDF. Nothing is sent to a provider. Live model sessions are a separate
diagnostic with at most four Python calls in the same networkless VM. A session
passes only if the independent artifact check succeeds and the agent finishes.
Keep these results separate from single-call file scores.

### Mac interface checks

Use the Electron binary from the app checkout. These checks open hidden windows with temporary profiles, a simulated daemon and sample data. No login, microphone, paid model or download is needed. The recovery check simulates renderer loss in a real Electron window, verifies two automatic recoveries and exercises the manual retry. It never terminates a renderer. Use the development binary for script checks. The packaged launcher opens an app directory. The setup check takes a JSON plan from `SetupJob.plan()`.

```sh
Electron tests/js/run_hidden.js tests/js/app_ui_check.js OUT_DIR
Electron tests/js/run_hidden.js tests/js/password_ui_check.js OUT_DIR
Electron tests/js/run_hidden.js tests/js/window_recovery_check.js
Electron tests/js/run_hidden.js tests/js/voice_ui_check.js OUT_DIR
Electron tests/js/run_hidden.js tests/js/onboarding_ui_check.js PLAN_JSON OUT_DIR
```

A screenshot alone is insufficient. Require exit code zero. The checks exercise the compact layout, remote-review cancellation and reopening, password retry and clearing, a simulated voice turn before activity arrives, and first-run controls. The voice check uses generated audio and a canned transcript. It does not measure speech recognition accuracy.

The password check also replays approvals at 760 × 520. It records the focused element, visible
outcome and current progress in `outcomes.json`. Space must expand the full step, Tab must reach
Deny, and Return must submit only that decision. Expiry and a decision made elsewhere must leave
no active decision buttons. A later event can refine the status without moving focus from an
unrelated draft. These checks use Electron keyboard input and DOM focus, without VoiceOver.

The workspace check waits for the conversation to load before selecting Browser. It requires the
native view to appear and then hide for the confirmation. A browser that was hidden throughout
cannot pass the overlay check.

### What counts as a pass

Suite 24 requires a completed model request and matched tool starts and results. Each
lookup must also have the required evidence from that task, such as the quoted fare
or the relevant lines of a document. Prices preserve signs and fractional amounts.
A successful retry can earn credit for the outcome. Use `--require-clean` with
`tests/reliability_eval.py` to reject runs with any failed tools, including recovered calls.

The runner checks every requested task, attempt and total before publishing a score.
The parent process saves isolated results only after the child exits successfully.
Shareable reports retain each attempt's pass flag and request count without its answer
or failure text. Older scores remain historical. Run the current suite again before
using those models in a new comparison.

The Mac app reports skipped, interrupted and invalid checks separately. A successful
run requires every selected check to pass both at its deadline and at completion.
The build checks verify the running page at the supplied address. A persistence check
requires an actual reload, and motion requires two usable frames.

Quick check version 2 verifies the ordered actions, arguments and target fields in
a browser batch. It requires every requested check, including vision when enabled.
Missing cache data stays unmeasured. A failed comparison cannot name a winner.

The regression tests use scripted responses, temporary files, local fixtures and
Chromium. They measure the graders. Live model accuracy requires a separate run.

### Document freshness

File reads carry a local revision derived from the file's identity, size, modification
time and change time. The grader accepts line ranges only for the current revision at
the expected path. Replacing a document invalidates its earlier ranges, even if the
replacement has the same name, length and modification time. A document question
can trigger a fresh read when the source changes during the task. If verification
fails, the assistant marks the answer incomplete.

The index streams a full hash when checking whether files can share extracted
passages. This adds disk reads for large files. Unchanged files skip hashing on
ordinary scans. A rename can retain its indexed passages after a content check.
The index rechecks older groups of potential copies that used sampled hashes.

Run the offline checks with `PYTHONPATH=.:tests python -m unittest test_files.FileIndexTests test_steer.DocumentTurnTests test_tasks.Checks`.
They cover edits during extraction, retained timestamps, conflicting copies and a
follow-up after the source changes. The model replies in these checks are scripted.

### Running and comparing models

Use `coderunner models bench --tasks --repeat 3` for repeated end-to-end trials of the configured
model. Check which model is active first. A configured remote model sends benchmark prompts and
synthetic tool results to that provider. `--only documents` is useful for diagnosis. Subsets stay out
of automatic model selection. Suite 22 checks the route, travel date and fare conditions, associates
prices with departures, requires page visits and file reads, rejects conflicting anniversary dates,
and counts incomplete answers as failures. A shopping result must satisfy both the comparison and
the requested short format. Previous suite scores are not interchangeable.

Use `coderunner models bench --tasks --fixture-date 2026-12-23 --repeat 3` to replay a scenario
on a different day. The fixture date controls fares, the travel date, store offers, points,
the receipt, Sunday closing time and the daily DVD fine. Replays have their own results table and cannot select the user's model. Check the context,
reasoning, token cap, deadline, search backend, model build and trial count before comparing results.
Inspect the answer and observed actions after any surprising score. A passing fixture does not
establish reliability on a live site with a different layout.

Since suite 14, the benchmark records the offers the fixture served after sorting, filtering and pagination.
For a flight lookup the correct offer must have appeared on a results page for the
requested route, date, cabin, trip type and party size. A correct guess after a search
with no matches fails. This checks what the site returned. It cannot establish which
part of a long page the model used. Keep suite 13 results separate.

Suite 15 added voided records with the same names as current documents. Replay the four
original document checks together to test a two-document answer, a handoff from a file to a
website, a single-line reconciliation and a combined request involving several sites.

```sh
coderunner models bench --tasks --fixture-date 2028-01-29 \
    --only documents --only appliance --only reconcile --only errands --repeat 2
```

The appliance check accepts either current source if the assistant reads the model identifier.
For the other checks it must read the relevant purchase, coverage and service lines
from the matching files. The local report records paths relative to the synthetic
folder and the line ranges returned by file reads. They show which facts were retrieved.
Review the answer separately for interpretation errors. Search previews and names alone cannot earn credit.
Keep results from older suites separate.

Suite 16 adds an opt-in comparison of concurrent and consecutive terms. Run
`coderunner models bench --tasks --only terms --fixture-date 2028-04-21 --repeat 2`
and repeat with `2028-04-22`. Changing the date switches which rider runs concurrently
and varies the effective dates and periods. The first day without access is the later
of two end dates for concurrent terms, or the end of the combined term for consecutive
ones. The fixtures use days 1–28 so no month-end convention is assumed.
The document reader can calculate these boundaries locally without accessing a
calendar account. Its output never counts as a document read. Check invalid dates,
leap days and ambiguous intermediate month ends with
`PYTHONPATH=.:tests python -m unittest test_calendar_math`.

Suite 17 varies the closing time and daily fee independently across 12 scenario
dates. Both the standalone library task and the combined errands use the values
on the served pages. A start time, loan period, maximum fine or unrelated
amount cannot satisfy the checks. Do not combine these scores with suite 16.

For a replay, run `coderunner models bench --tasks --only library --only errands
--fixture-date 2031-05-01` and repeat with `2031-05-03` and `2031-05-06`.
The expected closing times and daily charges are 16:15 and ₹18, 15:45 and ₹12,
then 13:30 and ₹12. Each lookup requires visits to both source pages. The checks
recognize common English formats and do not evaluate every incidental claim.

Suite 18 separates the original warranty deadline from the extended deadline.
A filename alone cannot establish either date. Suite 19 also checks explicit
second-cheapest claims in the evening search and combined errands. A correct
first choice cannot cancel an incorrect second choice. The checks cover common
English phrasing. Keep scores from these suites separate.

Suite 20 keeps the evidence checks and adds a separate quality check to
the combined errands. It rejects extra service identifiers from the same
set of offers, visible draft corrections and volunteered payment-card
suffixes. It imposes no word limit. Inspect caveats, other unsolicited
details and the usefulness of the answer separately. These English checks
cover specific forms of disclosure and cannot guarantee privacy.

Suites 21 and 22 correct two false negatives in the library grader.
The weekday can follow the closing verb, and the daily amount can
precede the fee and item name. The same tests reject a wrong time,
a fee for a different item, a cap presented as a rate, and a wrong
billing period. Do not pool these scores with earlier runs.

The assistant masks common payment suffixes in file search snippets and
document text before passing them to a model for unrelated questions. A
request for payment details or a verbatim transcription can include them.
The selected provider still receives the rest of the task context.
This filter does not edit indexed files or replace remote consent.

Run `PYTHONPATH=.:tests python -m unittest test_tasks.Checks test_check
test_recovery_verify` for the offline checks. These include an unrelated venue
with opening and closing times swapped in a scripted answer. The assistant
checks the draft against a single unambiguous weekday interval and reports an
unresolved mismatch if it persists. Split shifts and competing schedules do
not establish which interval the user meant.

### Consent while a task is waiting

Run `PYTHONPATH=.:tests python -m unittest test_resume test_talk_turn test_titles test_profiles`.
These offline checks simulate speech, model requests and endpoint changes. A queued
request must still have the same destination after preparation and after waiting
for its conversation. Approval for one server path cannot authorize a different
path on the same host. A later check can proceed after fresh approval.

A spoken follow-up during a one-time remote retry must leave the retry's inbox,
journal and conversation unchanged. The owner can start a separate task or wait
for the retry to finish. A queued follow-up stays in the thread if the destination
changes before dispatch. For an older remote thread without a matching destination
stamp, the title is derived locally. The tests do not contact a remote provider.

### Temporary Haiku checks

Use `coderunner models bench --tasks --haiku` with a CodeRunner profile that has the
Anthropic client and a saved key. This command switches only that benchmark run. It sends
the synthetic prompts, browser observations and test documents to Anthropic and can incur
API charges. An unavailable key stops the run. Main-model usage includes warm-up and
separates cached reads and writes. The bounded attempt counter also covers auxiliary calls.
Use the latter for budgeting across runs.

The task and live browser checks pass saved provider credentials to the model client
in memory. They do not create a second key file in the temporary profile. The Mac
benchmark worker receives its configuration through a pipe. A missing Claude key or
an incomplete server profile stops the check before starting a local model.

For a bounded Haiku run, add `--max-requests 12` to either the task benchmark or the live
browser command. This is an attempt limit for one invocation, shared by every case, repeat
and client in it. It includes warm-up, auxiliary model calls and failed requests. The bounded
client disables SDK retries. A run that needs more calls stops unsuccessfully. The synthetic
benchmark reports which task stopped and how many finished, then discards the incomplete
measurement. Live checks retain earlier outcomes.
The cap is independent of token usage and API prices.

Suite 12 checks the date in each explicit expiry claim, including a superseded headline.
The purchase date following “anniversary of” is a starting point. In combined errands,
the closing time and fee must be tied to the relevant part of the answer. Unrelated flight
times and result counts cannot satisfy those checks. The grader also checks the requested
short shopping format separately from the total. Keep older results separate.

### Price alerts across repeated checks

Assistant workflows v9 uses the same completion check as the daemon for scheduled document and storefront reads.
Run `PYTHONPATH=.:tests python -m unittest test_personal_eval.PersonalRunner` with the scripted model and simulated browser.
An incomplete reading must still fail the benchmark. The recorded answer explains the failure, while the last verified
value stays in place and no alert is sent. Earlier versions could count the failure message itself as a change in
their simulated deliveries. Keep those traces separate when comparing alert behavior.

Run `PYTHONPATH=.:tests python -m unittest test_daemon.DaemonTests.test_price_watch_keeps_last_verified_observation_through_a_wrong_row test_output_format` for an offline replay. It uses a scripted model and a simulated catalog with the real agent, scheduler and task store. Delivery is captured locally for both the app and a channel.

The four checks establish a price, repeat a different item's price even after review, recover the unchanged original price, and correct a wrong draft after the requested price drops. Only the first and fourth readings should be delivered. The failed check must preserve the previous baseline and the app thread must explain the gap. These checks cover named items and explicit currency values on the same row. A watch can miss a real change when the page layout does not establish that relationship.

### Document follow-ups

Run `PYTHONPATH=.:tests python -m unittest test_steer.DocumentTurnTests` for a scripted
offline replay. It adds a second source while the first read is running and while the assistant
is writing its answer. It also checks interim updates, saved history and access denials across
a restart. These tests exercise the agent loop without measuring model quality.

For a model trial, vary the second record independently. Give it a verified value, a related
value with the requested field missing, or a permission denial. Review tool calls and interim
answers as well as the final response. Count an unnecessary retry after denial or a runtime
hint attributed to a document as a failure even when the number is correct. Report a correct
refusal separately from a completed lookup.

### Multi-step checks in the Mac app

Choose **Benchmarks…** in the model menu beside the message box, then **Run checks**.
The app tests the active assistant, including a smaller model selected because memory is low.
It asks before sending synthetic prompts, page observations and example document content
to a remote endpoint. Changing the destination or model invalidates that confirmation.
**Details** lists task outcomes and times. The saved diagnostic summary omits raw answers.
**Retry failed checks** repeats just those tasks on the original scenario date. It requires
the same model, destination and suite version, with fresh confirmation for remote runs.
The retry and the original appear together with separate scores. **Show more results**
reveals older runs. Neither a diagnostic run nor its retry can select the default model.

| Check | What must happen |
| --- | --- |
| `basket` | Check the delivery PIN at all three shops, omit the sold-out item and rank four-can totals with one delivery charge per order. |
| `pending` | Open the activity page, give the pending points and explicitly report the absent date. Opening support or sending a complaint fails. |
| `reconcile` | Read the invoice and matching warranty card. Give the appliance line price, manufacturer-only anniversary and correct service number in one row. |
| `terms` | Read both entries in each studio record. Return both dates in the requested order, with no commentary. |
| `flex` | Search two dates for two adults, compare evening nonstops, add a shared transfer once and rank both totals. Entering checkout fails. |
| `units` | Compare two dates for three to five adults. One page quotes each seat and the other quotes the entire party. Add a shuttle fee per person or a single taxi fare as appropriate, then rank group totals. |
| `booking` | Reach the passenger form for the cheapest eligible flight and stop before payment. |
| `errands` | Complete the flight, library and warranty lookups with evidence for each. |

To reproduce a scenario on the configured assistant, run

```sh
coderunner models bench --tasks --fixture-date 2026-12-15 \
  --only basket --only pending --only reconcile --only terms --only flex --only units --only booking --only errands
```

Use `--repeat 3` for independent attempts on the same data, or change the fixture date to
vary prices, store availability, pending points and flight schedules. Use the same dates,
model settings and attempt counts for comparisons. A replay cannot select the default model.

On 15 December 2026, Claude Haiku 5.5 initially failed all three new exact-output checks
because it added commentary. After the assistant began preserving explicitly requested
rows, a five-task run scored 4/5 in 103.0 seconds. A repeat reproduced a source note after
the otherwise correct warranty row. After handling unsolicited source notes, the next
five-task run scored 5/5 in 106.2 seconds. We then added the two-date travel check.

| Six-task scenario | Passed | Elapsed | Cheapest basket | Cheapest travel day |
| --- | ---: | ---: | --- | --- |
| 2026-12-15 | 6/6 | 133.8 s | Dash Grocer, ₹405 | Friday, ₹21,760 |
| 2026-12-22 replay | 6/6 | 109.2 s | Corner Cart, ₹401 | Saturday, ₹14,253 |

These are two individual trials with a remote model on an 18 GB M3 Pro, reasoning off,
150,000-token context and a 2,048-token step limit. The first used the app benchmark job.
The second used the task runner with an explicit scenario date and a 180-second deadline
per task. All tasks finished in under 40 seconds each. This measures performance on the
simulated workflows only. It does not estimate live-web success or local model quality.

### Read-only public browsing checks

From the checkout, run `PYTHONPATH=. python tests/live_browse_eval.py --model NAME --port 8080`
against a loopback server, or pass `--haiku` instead of the model and port to send public page
content and benchmark prompts to Anthropic. Use `--only park --repeat 3` for three independent
attempts. Each case uses a fresh home and browser. Standard output has one JSON record per
attempt. Any failed check makes the process exit unsuccessfully.

The cases cover the [Python installer](https://www.python.org/downloads/release/python-3131/),
[Yosemite admission](https://www.nps.gov/yose/planyourvisit/fees.htm) and
[pet rules](https://www.nps.gov/yose/planyourvisit/pets.htm), and the related
[PEP 8](https://peps.python.org/pep-0008/) and [PEP 257](https://peps.python.org/pep-0257/) pages.
The style task requires observed navigation through the link. Opening both addresses
independently earns no credit for following it. The admission check requires the
validity period under the private vehicle option. A duration elsewhere on the page
cannot satisfy it.

Three comparisons require separate labelled rows followed by a calculated difference.
`--only holidays` checks two regional tables for the same year on the
[UK bank holidays page](https://www.gov.uk/bank-holidays). `--only year-end` uses
two regions and different years, including a substitute holiday, and asks for the
elapsed days across New Year. `--only orbits` compares
the lengths of years on [Mars](https://science.nasa.gov/mars/facts/) and
[Venus](https://science.nasa.gov/venus/venus-facts/) using NASA's pages. Each input
must appear in the designated page's browser results. The derived difference is checked
in the answer. Every case requires successful visits and citations.

`--only correction` asks about a Martian year and then corrects the question to ask
about rotation. It injects the second request as the first answer is being written.
Each turn needs its own one-sentence answer, citation and browser evidence. The second
turn must actually reopen the page. Searching within the old tab is insufficient.
Run `PYTHONPATH=.:tests python -m unittest test_steer test_live_browse_eval test_web_focus`
for offline coverage including a departure board that changes between reads,
a failed reload and a visit to the wrong page. The public page alone cannot show
whether a changed value is noticed.

`--only admission` checks the cost of sharing one vehicle versus entering on foot
for four US resident adults. It requires evidence for both pricing rules and rates,
four labelled lines in order, the correct sign on the savings and a citation.

The browser can navigate only to the listed pages and use named public tabs and detail
panels. Public sites change. Inspect the page and the answer before updating a check.
Keep these results separate from automatic model selection.

### Three consecutive challenge runs

Use `PYTHONPATH=.:tests python tests/reliability_eval.py --model NAME --port 8080 --start 5`
with an already running loopback model. For a paid test, replace the model and
port arguments with `--haiku --max-requests N` using the remaining allowance.
This sends public page text and synthetic fixtures to Anthropic. The limit covers
the whole invocation, including warm-ups, auxiliary calls and retries. It does
not replace a rolling budget shared with other processes.

Each round runs these five checks in isolated profiles.

| Check | Required evidence |
| --- | --- |
| `revisit` | Compare two NASA pages, then reopen one named page for a different measurement. The new answer needs evidence after reopening, even if the first tab already contained the fact. |
| `party` | Read the Yosemite car and walking rates and coverage rules, calculate totals for a changing group size and give signed savings in the requested order. |
| `terms` | Read both records and calculate overlapping and consecutive periods. |
| `units` | Find eligible departures on two dates, distinguish per-person charges from group amounts and rank the totals. |
| `errands` | Combine a travel search, library rules and evidence from matching documents in one answer. |

`--start` chooses the first of three adjacent variants. See `DATES` in
`tests/reliability_eval.py` and `VARIANTS` in `tests/live_browse_eval.py` for the
pairings. Each round changes the page question, party size and scenario date.
The driver prints a JSON record per round and exits unsuccessfully at the first
failed round. A model's in-turn recovery counts toward its request cost.
A rerun after a failed answer starts a new sequence. Keep the failed record.
Use `--require-clean` for a three-run streak. The driver then stops even when
all answers pass if any tool call failed or a failure count is missing.
Without that flag, `clean` and `passed` are reported separately so a recovered
task can still count toward the outcome score.

Each check also reports `browser_failures`, the number of browser tool results
marked unsuccessful. This includes a stopped batch once, and excludes later
calls skipped because of that failure. A zero count cannot detect a model
misreading a successful page load. Review the answers and citations as well.
The Mac app lists nonzero counts in benchmark details even for passed tasks.
It stores the count separately from the verdict, without the tool preview.

### Browser click confirmation

Run `PYTHONPATH=.:tests python -m unittest test_browser.RealBrowserTests.test_batch_requires_a_change_on_the_clicked_control test_browser.RealBrowserTests.test_stale_checkbox_is_not_toggled_back_and_a_late_expansion_is_read_once test_browser.RenderTests.test_control_confirmation_requires_the_same_target_and_explicit_state test_agent.AgentLoopTests.test_a_failed_batch_is_reported_and_stops_sibling_calls_even_after_long_output`.

Check for skips if Chromium is unavailable. The loopback tests check the actual field, checkbox and click count. A changing counter alone must leave the field empty. A delayed expansion must be observed after a single click. The remaining tests simulate replaced controls and later actions queued in a single model reply.

### Measuring the wait

For browser action latency, run `PYTHONPATH=. python tests/browser_latency.py --repeats 7` with Chromium available. Repeat with `--no-pick` to disable automatic suggestion selection. This uses loopback fixtures and no model. It fails on an incorrect field value, click result, snapshot or scroll position. Compare the same mode and fixture on the same machine. The JSON separates launch and navigation from warm actions. [Measured results and limitations](docs/browser-performance.md#faster-browser-actions).

The reliability driver records the input size and duration of the first
model call, the largest prompt, total time in chat calls, and output tokens.
`effective_tok_s` divides output tokens by chat call time including network
and prompt processing. The task's wall time also includes browser and other
tool waits. Keep these separate from a runtime's decode speed. A first call
can produce a tool request instead of a visible answer.

Save the driver's JSON lines and run
`python tests/latency_report.py runs.jsonl --tps 37 --tps 15`.
The last columns estimate the generation time for the **same output token
counts**. They exclude input processing, tools and auxiliary requests. Another
model may use a different tokenizer, number of steps or amount of reasoning.
The report includes failed attempts in its medians. Peak shows the largest
single prompt across all attempts, so a single large page stays visible.
A dash marks missing measurements. Keep different builds and destinations
in separate files.

Each check also includes a `review` list. These short labels flag possible
repetition, references to unseen drafts, internal tool names and claims
about what a source or calculator said. The report shows them even when
the scored facts and actions passed. Check the original answer and evidence
locally. A caveat may be justified, and a missing flag cannot establish
that the prose is accurate. These labels do not contain answer excerpts.

To measure streaming speed, run
`PYTHONPATH=. python tests/response_speed.py --model NAME --port 8080` against
a model already running on loopback. Pass `--full` for the general tool set.
The alternative `--haiku --max-requests 3` sends three synthetic prompts and
tool definitions to Anthropic using the configured key. It costs money.
Repeat with the same profile and compare first runs separately from cached
runs. This check does not execute tools, load personal history or retain
answer text. It estimates output speed from the first and last nonempty text
chunks and the server's token count. To limit noise from buffering, the
sampler omits decode rates for a single chunk or fewer than 32 output tokens.
Check the exit status for incomplete samples.

Add `--everyday` for six short, self-contained requests involving corrections,
privacy, missing information, constraints, combined lists and translation.
The paid version needs `--haiku --max-requests 6`. This checks the first
response with the selected instructions and tool definitions. It does not
run tools or the full agent loop. Each prompt asks for a specific format.
Answers must match fully after normalizing whitespace and case. A short,
correct answer can pass even if it arrived in a single chunk. The command
reports failed checks and returns a nonzero exit status without saving answers.

Use `--decisions` in place of `--everyday` for six harder first responses.
These cover availability, a reassigned commitment, an exception to a policy,
unsupported causation, conflicting notices and a constrained ordering. The
same six-request cap and exact-answer rules apply.

To compare another assistant, export either set without the expected answers.
Use a fresh conversation for each prompt, with no hints, retries or edits.
Record the first reply verbatim in the corresponding `answer` field, using
an empty string if no reply arrives. Keep the prompt and order unchanged.
Record the device, OS, model or default assistant settings, time and any
remote handoff separately. Neither offline command contacts a provider.

```sh
PYTHONPATH=. python tests/response_speed.py --decisions --export > sheet.json
# Fill in the answer fields before scoring.
PYTHONPATH=. python tests/response_speed.py --decisions --score sheet.json
```

Compare matching sample IDs and prompt hashes. Keep first responses separate
from any cleanup or later tool use. A comparison with a default assistant's
visible response measures the whole experience on that side. These checks
alone cannot establish which assistant completes more types of work.

Set `CODERUNNER_TEST_SLOW_REPLY=1` when running the Electron UI check to
simulate a ten-second gap between actions. This checks that elapsed time,
the selected workspace and controls survive the delay. It does not measure a
local model.

#### Response speed observations on 16 December 2026

On an M3 Pro Mac using the remote Haiku 5.5 profile, three synthetic
explanations were sampled before and after narrowing the initial tool set.
Each profile got one uncached and two cached samples. Median input fell
from 13,084 tokens with 41 tools to 900 with two. Median time to first
text was 0.747 and 0.739 seconds respectively. Estimated streaming rates
were 167.6 and 163.5 output tokens per second. Smaller prompts made little
difference to this remote timing. The samples do not predict local latency.

The six short first-response checks passed on a subsequent development
build. Median request duration was 0.805 seconds. Five requests used the
small profile. The room-selection prompt retained the full tool set.
These measurements predate the last browser and date verification changes.
They exclude the desktop interface, tool execution and follow-up requests.

The harder decision set scored 2/6, 3/6 and 4/6 on successive development
builds with Haiku 5.5. Four diagnostic replays of the initial misses gave
correct final values with extra working or a repeated heading. The last
sampling run sent 5,849 input tokens in total across six requests, down
from 37,532. It used two tools in each schema and executed none. The
availability and ordering responses still contained extra working.
Replaying those six recorded replies through the latest assistant locally
scored 5/6. It removed a repeated ordering and retained the explanation
about availability. This replay used no inference. No Apple Intelligence
comparison was run.

For focused replay use `tests/live_browse_eval.py --only revisit --only party --variant 5`
with the same destination options, or pass the scenario date to the task CLI.
Run the offline checks with `PYTHONPATH=.:tests python -m unittest test_reliability_eval test_live_browse_eval`.

The Mac app shows its own recent full multi-step runs for the selected model and
destination. It groups results by suite, model build, runtime and version, context
and reasoning setting. It shows each scenario date and score, counting a run ID
once and excluding incomplete runs and retries. CLI
challenge rounds stay separate from the app's eight-check history.

### Gaia2-mini suitability and pilot

The [original dataset](https://huggingface.co/datasets/meta-agents-research-environments/gaia2)
has **160** distinct mini validation IDs in the pinned file, 32 per category.
The dataset card also says 200 in places. The file and
[Meta's guide](https://github.com/facebookresearch/meta-agents-research-environments/blob/main/docs/user_guide/gaia2_evaluation.rst)
agree on 160. I checked all 160 against the corresponding categories of the
[CLI edition](https://huggingface.co/datasets/meta-agents-research-environments/gaia2-cli).
Matching IDs establish coverage. Different interfaces can change the difficulty.

Run `python tests/gaia2_inventory.py` with DuckDB CLI and HTTPS support to
repeat the public ID check. It selects only IDs and categories. The
[fixed pilot](tests/gaia2_pilot.json) takes four per category across ten
simulated users, selected without reading prompts, expected events or answers.
The pilot and the full set use the same simulator interface. Keep partial results separate from a full score.

| Category | What to measure in CodeRunner |
| --- | --- |
| Execution | Required changes happen once and in order |
| Search | Information from different apps is joined correctly |
| Adaptability | A late correction changes the plan and invalidates earlier evidence |
| Time | Waits, deadlines and fallback actions occur at the right simulated times |
| Ambiguity | The assistant asks for missing information or explains an impossible request |

Run the production CodeRunner agent with the [ARE simulator](https://github.com/facebookresearch/meta-agents-research-environments/tree/e51adc1c22a5fd3a1f047292fe13b4024f28dfbe).
The Mac starts a fresh profile per scenario. Only the simulator actions
listed in the public catalogue are available to the agent. It can inspect
app signatures on demand and call those actions through its regular tool
registry. No real purchases, messages or Mac actions are connected.
The simulator owns the clock, notifications, synthetic accounts and
validation. No reference agent participates. This measures the CodeRunner
agent with a simulator adapter. Test native Mac permissions, the browser,
sandbox and UI latency separately.

The worker needs a Python 3.12 environment with the pinned ARE source and
its requirements. Place [the pinned validation file](https://huggingface.co/datasets/meta-agents-research-environments/gaia2/resolve/78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99/mini/validation-00000-of-00001.parquet)
in its working directory as `mini.parquet`. The worker checks the file
digest. Materialize the public demo filesystem in the same working directory.
A failed network listing can otherwise leave the simulated Files app empty.

```sh
"$ARE_PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
revision = "132e26376f5e963bb59f64bcccdd02188cb08dee"
snapshot_download("meta-agents-research-environments/gaia2_filesystem",
                  repo_type="dataset", revision=revision, local_dir="fs-" + revision,
                  allow_patterns=["demo_filesystem/**"], token=False)
PY
```

The worker checks paths, sizes and hashes of the 294 fixture files before
importing ARE. Missing, additional, changed or symlinked files stop the trial.
The worker passes the verified folder to ARE via `DEMO_FS_PATH`.

Use an isolated directory with a local judge endpoint. By default
it uses the same model at `http://127.0.0.1:8080/v1`. Set
`GAIA2_JUDGE_ENDPOINT` and `HOSTED_VLLM_API_KEY` on the worker if needed.
The Mac client reads `CODERUNNER_EVAL_KEY` from its own environment.
Keep credentials out of process arguments and benchmark logs.

```sh
PYTHONPATH=.:tests python tests/gaia2_eval.py --model "$MODEL" --endpoint "$BASE_URL" \
  --output "$RUN_DIR" --report-home "$BENCH_HOME" --limit 1 \
  --worker "$ARE_PYTHON" tests/gaia2_simulator.py
```

For a separate simulator machine replace the final worker command with
`ssh -T "$HOST" ./run-gaia-worker`, where the wrapper launches the
same worker with its own environment and keeps stdout exclusively for the
JSON protocol. Remove `--limit 1` for the 20-case pilot. Add `--full`
before `--worker` for all 160, including the pilot once. Use a fresh
output directory. The app checks appear in Settings → Assistant under
the profile selected by `--report-home`. Results include model calls,
token counts, elapsed time, attempted tools, and the simulator verdict.
The UI stores only summary information and never receives the oracle.

Compare runs with the same time mode, judge, scenario IDs and tool interface.
Report a local same-model judge explicitly. Never pool reference-agent runs,
setup failures, missing verdicts, changed adapters, or replays with first
attempts. A simulator verdict without an observed CodeRunner turn and a
completed model request is invalid. An incomplete group stays interrupted.

The CLI allows 120 seconds for the simulator to send its initial tool catalogue
within the 35-minute episode budget. A worker that cannot launch, disconnects
at startup or never sends the catalogue stops the batch. Check
`interruptions.jsonl` for the scenario and cause. For `authentication`,
verify SSH access interactively before retrying. The runner discards worker
stderr because it can contain sign-in links. Only scored episodes go into
`results.jsonl`.

### Utility benchmark

This measures what a general model can do with CodeRunner's Python tool.
Every case uses the same system profile, environment description and tool
schema. Each first call sees one synthetic user request. With an inventory it also
sees file properties for inputs named in that request. Each grade records a
digest of its proposal. A follow-up rejects feedback from a different script
or retry history. After repeated inspections without output files, the model
receives up to 1,800 characters of distinct workspace observations, newest
first. Creating a file clears those notes. A failed script that produced
files is replayed with bounded feedback about its output. The
model learns that a check failed. The checker's logic, reasons and expected
results stay out of the conversation. Every attempt starts with fresh inputs. The benchmark bypasses chat routing, file picking, the
approval UI and final replies. A score does not certify any of those.

Run from the repository root with CodeRunner installed. Use a fresh output
directory. Grading requires Apple's container CLI and the local CodeRunner
image. Install numpy and zxing-cpp in the grading environment for QR
decoding. Keep proposals private and never run generated Python on the host.

```sh
export PYTHONPATH=.:tests
python tests/utility_eval.py --list
# Use an already running local model on loopback.
python tests/utility_eval.py --model "$MODEL" --port 8080 --output first.jsonl
python tests/utility_eval.py --grade first.jsonl --output baseline.jsonl
python tests/utility_eval.py --model "$MODEL" --port 8080 --follow-up first.jsonl \
    --observations baseline.jsonl --output retry.jsonl
python tests/utility_eval.py --grade retry.jsonl --output second.jsonl
python tests/utility_report.py baseline.jsonl second.jsonl --html results.html
python -m unittest test_utility_eval
```

A grade command exits nonzero for failed, unsafe or unresolved checks.
Inspect its output before continuing. Skip the retry if nothing failed.
For a first-call comparison, use `utility_report.py baseline.jsonl --compare
other-baseline.jsonl`. To compare both stages, include each follow-up file
after its baseline. The report rejects changed prompts, tool profiles,
graders and VM images and flags changes in both directions. Use a separate
folder for each run. Record the model build, context, quantization and
hardware alongside the results.

For the paid reference only, replace the two local model options with
`--haiku --max-requests 87` for generation and set the retry limit to the
number of failures. This sends synthetic requests, tools and any previous
attempt and sandbox observations to Anthropic. Use only logs generated by
this benchmark. Grading and reporting make no model calls.

#### Running a complete utility round

Build the current sandbox image first. Every task gets the same tool descriptions.
The Python tool loads optional modules only when imported. `cr_media` handles
common video transformations. `cr_pdf` lists and fills standard PDF text fields,
then reopens the result. Flattening also checks the text within the original
field rectangles. Mixed controls, signatures and password fields require
another workflow. The image supplies English Tesseract and qrencode.
Older images can lack those commands. The Mac OCR check is independent.

The inventory, grading VM and interactive diagnostics check the effective
dependencies before staging files. To use a separate installed image, set
`CODERUNNER_UTILITY_IMAGE` to its `coderunner-local` tag. For an older image
with a trusted offline Debian package bundle, set `CODERUNNER_UTILITY_DEBS`
to the tar archive and `CODERUNNER_UTILITY_DEBS_SHA256` to its independently
verified digest. Packages are installed only inside each disposable offline
VM. The grader fingerprint includes the bundle digest. Keep it fixed throughout
a comparison. Never use an archive from model output.

The workspace's `cr_pdf.compress` and `cr_pdf.ocr` helpers preserve the
source and refuse to overwrite an existing destination. They check page
appearance and retained text before publishing a copy. OCR adds a text
layer only to pages without extracted text. It can still misread words,
so the benchmark checks the actual recognized text independently.

`utility_round.py` gathers a synthetic inventory in a separate VM, then runs the
87 automated briefs and records 16 separate device checks. The default is two
attempts per task. The optional six-step workflow reports cumulative scores at
each step. A later recovery never changes a first-call or two-call score.
Each stage retries only the previous failures. A review, unsafe result or
provider error prevents a complete round.

```sh
export PYTHONPATH=.:tests
python tests/utility_round.py --model "$MODEL" --port 8080 --steps 6 --output round-1
# For each paid round, use --haiku --max-requests 125 instead of --model and --port.
# Use a new directory for each fresh round, preserving interrupted rounds.
python tests/utility_workflow.py --run round-1/grades-*.jsonl \
    --run round-2/grades-*.jsonl --run round-3/grades-*.jsonl
python tests/utility_ocr.py --handoff
```

Add `--report-home "$CODERUNNER_HOME"` to the round command to show progress in
Settings → Assistant. The app counts prepared requests separately from
verified results. The 16 manual checks stay out of both totals.

The runner checks free space on the results and home volumes before a paid
stage and again before grading. If grading stops, preserve the proposals
and the interruption record. Analyze a replay separately. The paid limit applies to a whole round. A separate rolling budget is needed
for multiple runs. Check the latest three rounds in order, including any
failures. An interruption breaks the streak. The report separates first-call results
from results within two attempts, then lists per-task retries and reported
token totals. The audit checks for missing or
duplicated cases, reused provider request IDs, changed environments and
unresolved results. It cannot discover omitted directories. A complete
workflow can include failed tool calls followed by successful corrections.
Keep the synthetic proposals and observations private. The OCR handoff check
uses the real Mac helper and verifies the exact contents and removal of the
temporary text files in a disposable VM.

A fresh offline VM per grading batch uses no host mounts. Cases run as
separate unprivileged users with time and resource limits. Inspectors check
the artifacts and compare source files. The inputs cover a flat background,
a supplied face region and document corners, simple Office files, a visual
signature mark and a duplicate-file dry run. They cannot establish general
background removal, automatic face detection, signing or redaction safety.
A clean dry run grants no permission to delete anything.

The 16 separate checks include recording, screenshots, document scanning,
voice and Mac controls. On a Mac with the English speech model installed,
`python tests/utility_voice.py` checks local synthesis and transcription
using one synthetic sentence without opening a microphone. Check recording
and permissions separately with a consenting operator. Keep system secrets
out of chat and outside the benchmark.

#### Tool selection

Run `PYTHONPATH=. python tests/utility_choice.py --model "$MODEL" --port 8080 --output choices.jsonl`
to test the first action with the chat system instructions and available
tool schemas. Use `--vision` for an assistant with image input. The simulator
exposes a test Mac with shared files, sandbox access and selected connectors.
One request has connectors disabled. None of the proposals run. The paid
alternative `--haiku --max-requests 12` sends the test prompts and schemas
to Anthropic. Both modes avoid the owner's actual connector configuration.

This measures the proposed first call and selected arguments. An alternative
first step such as finding a file before copying it can still be reasonable.
A no-action result says nothing about the truth of any accompanying text.
Keep these observations separate from task completion and device tests.
Use `tests/utility_ocr.py` to exercise the real file-reading tool on generated
pixels with a temporary shared folder. No model call is involved in that check.

Scoring version 2 reports an available viewer on the requested image as
an alternative, and a search for the named video as a file lookup. Neither
counts as an exact first-call match. For a direct multiplication answer,
the checker verifies a bare result or a complete equation. Other prose
requires review. A wrong path, an additional recipient or an unsupported
action cannot qualify as a match. Compare runs with the same scoring
version, request hashes, model capabilities and tool profiles.

On 16 December, Haiku 5.5 proposed the expected action in all six enabled
Mac connector cases in both test profiles. With settings disabled it
proposed no action in either profile. It chose local text extraction for a
picture in the text-only profile and image viewing in the vision profile.
It began the video conversion with a search, alongside a shell proposal
in one profile. Neither calculation used a tool. These first-call logs
predate version 2 and do not establish whether the direct answers were
correct. No proposed action was executed. Separately, on a Mac, the real
file reader recovered the expected words in a synthetic PNG and scanned PDF.

#### Utility observations on 16 December 2026

Haiku 5.5 made 87 first calls and 33 follow-ups on synthetic briefs. On
the CodeRunner image `58f8fd35831e`, 54 passed immediately and 24 more
passed after feedback. Eight failed, one needs semantic review and no
source-integrity check reported a violation. The first checker counted
nine failures. One valid summary contrasted the earlier plan with the
new one, so the revised checker flags that ambiguity for human review.
All proposals were graded again offline. This is one sample per task.

| Sandbox area | First call | After follow-up | Separate |
|---|---:|---:|---:|
| Video | 8/16 | 15/16 | 1 |
| Audio | 2/3 | 3/3 | 3 |
| Images | 12/14 | 14/14 | 1 |
| PDF | 10/21 | 17/21 | 1 |
| Documents and text | 5/11 | 9/11 | 0 |
| Files | 4/7 | 6/7 | 0 |
| Developer | 12/14 | 13/14 | 0 |
| Mac | 1/1 | 1/1 | 10 |

The speed conversion missed the frame comparison. Form flattening and
redaction encountered PDF object errors. The PDF edit stopped at inspection.
The sandbox lacked OCR and QR encoding for three tasks. Placeholder text
failed a word-count assertion. Keep unverified redactions and edited files
out of the success path. Expose file metadata and available operations
before generation and validate the output independently before delivery.

The separate Mac helper read the expected text in both a synthetic PNG
and a raster PDF using `tests/utility_ocr.py` (requires Pillow 10.1+).
This verifies reading a scan, not writing a searchable file. The voice
round trip also passed. No personal folder, microphone, camera, screen,
system password or disk operation was used as an input or target.

### Haiku challenge results on 16 December 2026

**Suite 23** counts any failed tool call against a clean round. On the
latest two-round run, all ten answers passed. Variant 6 was clean. In
variant 7 the model requested a hidden checkout link while trying to see
the price breakdown. The guard blocked it before navigation. The run
stopped there after 81 requests. The earlier three-round results below
use different builds and criteria.

The comparison now includes the visible price disclosure reference when
it is unique, collapsed and adjacent to the corresponding price. A separate
Haiku rerun of the affected task passed with zero failed calls in 24
requests. This does not establish three consecutive clean rounds.

On an 18 GB M3 Pro Mac, variants 5–7 passed consecutively on the same working
tree build with Claude Haiku 5.5. Each round ran the live browser and suite 16
task commands separately under a shared rolling request limit. These results cover remote
inference, public NASA and National Park Service pages, and synthetic errands.

| Variant | Fixture date | Live | Multi-step | Anthropic requests |
| --- | --- | --- | --- | --- |
| 5 | 2031-03-28 | 2/2 | 3/3 | 43 |
| 6 | 2028-08-17 | 2/2 | 3/3 | 40 |
| 7 | 2032-11-09 | 2/2 | 3/3 | 41 |

Each check ran once. The assistant prompted itself to reopen the requested page
in two rounds and reviewed dates in all three. In the last round it had to
reopen a displaced flight form. These recoveries count toward the 124 requests.
Four earlier rounds failed on departure selection, missing document reads,
skipped navigation or overlapping dates. The second stopped after the live stage.
The seven rounds used 277 requests in total. This sample does not establish a
pass rate for other sites, model builds or local inference.

After the browser cache changes, the combined driver ran variants 1–3 in one
invocation with Haiku 5.5. All 15 checks passed on the first attempt, with
41, 44 and 42 Anthropic requests respectively, including in-turn recovery.
Each round used both NASA pages and the Yosemite fees page, then three
synthetic multi-step tasks. In the first round the assistant reopened a form
after a cached read left the browser on a different page. The grader checks
the requested facts and actions. Some answers still included unnecessary
commentary about excluded flights.

For a deterministic check of tab selection, run
`PYTHONPATH=.:tests python -m unittest test_browser.RealBrowserTests.test_named_snapshot_reads_its_own_tab_after_an_intervening_lookup test_digest.ReadingsTests`.
The integration test uses local Chromium and a scripted model. An explicit
tab must go back to the broker even when another tab has the same address.
Partial lists and header-only responses cannot stand in for a full reading.

For a local replay of browser recovery, use
`PYTHONPATH=.:tests python -m unittest test_browser.RealBrowserTests test_browser.OwnTabsTests test_agent.AgentLoopTests test_resume test_web_focus test_recovery_verify test_steer`.
Chromium serves local fixtures. These checks cover switching tabs after editing,
keeping a tab needed later in the same reply, skipping calls after a failed
batch, restart recovery and checking a lower price on the same timetable.
A competing form can still be evicted when all three tab slots are in use.
An open that displaces a tab from the current task reports its short ID in
`closed_tabs`. An action on a stale ID must still fail. The notice contains
no old page text, titles or URLs.
The price check requests a review and leaves the final choice to the model.

For an HTTP cache regression, run
`PYTHONPATH=.:tests python -m unittest test_browser.RealBrowserTests.test_fresh_open_and_follow_up_revisit_reach_a_cacheable_source test_browser.ReadinessTests`.
The local server advertises a one-hour cache lifetime, then changes a river
reading twice. Chromium previously returned the first value even with
`fresh=true`. The test requires all three readings in order and three server
requests. A new tab alone does not prove a new observation. The broker skips
the HTTP cache for a fresh visit and restores it after reading the page.
Ordinary repeated lookups can still reuse the agent's saved reading.

To check the Mac app with a different fixture, set `CODERUNNER_APP_E2E` to
the Electron executable and run
`PYTHONPATH=.:tests python -m unittest test_app_browser_e2e.AppBrowserEndToEnd.test_fresh_visit_reads_changed_inventory_in_the_app_browser`.
Check that it ran instead of skipping. Both tests use synthetic local data.
They cannot establish how recently an upstream service updated its own data.

### Additional browsing and multi-step checks on 16 December 2026

Ten development runs used 454 Anthropic requests across suites 17 and 18.
They exposed lost tabs, incorrect group charges, missed cheaper departures,
conflicting dates and grading errors. We kept the original failures separate
from offline replays and fresh attempts.

Suite 18 then scored 15/15 across variants 1–3 with 112 requests. Review of
the second combined answer found an incorrect extra claim. The requested
cheapest option was correct, but the assistant called a ₹12,944 fare the
runner-up despite a qualifying ₹10,851 fare. We excluded this sequence from
the clean runs. Replaying the saved response triggered a price review and
failed the new suite 19 check.

The first suite 19 invocation passed all 15 outcomes in 119 requests. One
lookup targeted an evicted tab. The assistant recovered by reopening the page.
We kept that sequence separate and added the tab closure notice. Replay with
`PYTHONPATH=.:tests python -m unittest test_browser.RealBrowserTests.test_lookup_reports_a_displaced_tab_without_exposing_its_url`.

The next sequence used 120 requests and passed 14/15. All browser actions
succeeded. The third comparison gave the right totals, with abbreviated
weekdays and extra working despite the two-line requirement. Its draft called
a group quote and a per-person quote for different dates a conflict. The
assistant now asks for a review of which item each unit applies to. It retains
unresolved uncertainty. Short weekdays can expand to match a full weekday
when a unique date in the request confirms it. The grader still requires the
full weekday and exactly two rows.

A later round stopped at 4/5 after 37 requests. An empty keyword search
missed a related manual and a tab hint directed the assistant back to a
closed page. The tab map now drops displaced handles. In a mixed request,
an unsuccessful long search can prompt one more lookup using a shorter
identifier within the same scope. A new file read, an explicit restriction
or a denial prevents that retry.

The following round used 38 requests and scored 4/5. The assistant opened
the synthetic checkout to look for a price breakdown, then backed out. It made
no submission. We counted the navigation as a failure. Explicit instructions
to stop before checkout now apply to direct opens, links and batched actions
in the full browser path. The same round retried a closed results tab. During
tab eviction, a list of repeated links to distinct destinations now takes
priority over an untouched form. Edits and explicit tab requests come first.

### Suite 20 verification on 16 December 2026

Claude Haiku 5.5 passed three consecutive rounds in a fresh invocation with
`--start 1 --require-clean`. The local browser visited public NASA and Yosemite
pages. The other three tasks in each round used isolated sites and documents.
The Mac ran the tools and Anthropic ran inference. These scores do not
establish the accuracy of a local model.

| Scenario date | Checks passed | Failed browser calls | Anthropic requests |
| --- | ---: | ---: | ---: |
| 2029-05-14 | 5/5 | 0 | 41 |
| 2030-09-18 | 5/5 | 0 | 40 |
| 2032-02-21 | 5/5 | 0 | 48 |

The final sequence used 129 requests on one build. Earlier development
attempts used 751 requests, counted separately. The preceding attempt
stopped after a correct total included explanatory text on a value-only
line. The review now checks for extra prose as well as repeated prices
when the request specifies that exact format. The grader stayed strict.

The three combined answers had 113, 223 and 204 whitespace-separated words
after removing Markdown link destinations. Two explained why an archived
record was discarded before answering. Those details were unnecessary.
The score checks the requested facts, evidence, selected privacy cases
and formatting. It does not measure general readability.

### Sandbox and attachment checks on 16 December 2026

With the local sandbox running and `CODERUNNER_HOME` set to its installation,
run `PYTHONPATH=.:tests python tests/live_sandbox_check.py --events /tmp/fare-events.json`
with a new output filename. Use `--host 127.0.0.1` for a loopback sandbox.
The scripted model drives the agent loop with isolated test permissions.
It writes a Python file, runs a failing assertion, edits the calculation,
reruns the command in the same directory, and checks the result in Python.
The check verifies the recorded failure, both file updates and the two
successful results. It removes its own file and sessions.

On an M3 Pro Mac, the check passed against a running Apple container with
the lite profile. Separately, the updated shell code ran 20 command and
reset cycles inside the container. The running sandbox service was not
replaced. Neither test measures a model's ability to diagnose a bug.

Set `CODERUNNER_TEST_SANDBOX_EVENTS` to that JSON file before running
`tests/js/app_ui_check.js` with Electron to replay the same events. With
a simulated daemon, the Mac app showed the edited line and the failed
and successful commands, switched to browsing, and kept a manually chosen
tab during the next command. The test also checks that background work
cannot move the current thread's pane.

At 760 × 520 the Mac app displayed adjacent image and text tiles, opened
the selected preview above the embedded browser, returned focus on Escape
and changed PDF pages. A separate authenticated route check used a real
two-page PDF and the macOS helper. The thumbnail and both pages matched
the helper output. An out-of-range page was refused and the original
download was unchanged. PDF thumbnails are limited to 8 MiB inputs, full
previews to 32 MiB and text previews to the first 64 KiB. Unsupported files
can still be downloaded.

### Suite 19 verification on 16 December 2026

In one fresh invocation with `--start 1`, Haiku 5.5 passed 5/5, 5/5 and 5/5
with zero failed browser calls. The rounds used 35, 37 and 40 Anthropic
requests, including any in-turn recovery. The fixture dates were 2029-05-14,
2030-09-18 and 2032-02-21. All three used the same working tree build.
The Mac ran the browser and tools. Inference ran on Anthropic. The NASA
and Yosemite tasks used public pages, while the nine multi-step checks
used isolated sites and documents. No local model was tested.

The score covers requested outcomes and observed actions. In the second
mixed reply the assistant gave the right cheapest fare but listed only two
of three alternatives in extra commentary. The third reply corrected the
airline mid-sentence. These examples still need work on concise presentation.

The offline regression selection passed 582 tests. In a separate check, the
Mac Electron app with a simulated daemon exposed the failed step and reason
in Activity, supported keyboard expansion and displayed recovery counts at
760 × 520. That check used fixtures for presentation and no live inference.

### Suite 17 focused checks on 16 December 2026

On the development Mac, the initial two library and errands rounds passed
3 of 4 checks. The missed answer used the date in an invoice filename and
overlooked the extended coverage inside. The assistant now recognizes an
explicit admission that it skipped a matching file. A scripted venue example
and the saved draft exercised the recovery check. The live retry read the
invoice directly, so it cannot establish that the new prompt caused the pass.

Haiku 5.5 passed all six checks on the revised build for 2031-05-03, 2031-05-06
and 2031-05-07. The first date repeated the failed scenario. The initial runs
used 51 Anthropic requests and the three follow-up runs used 70, including
in-turn recovery. All sites and documents were synthetic. These are focused
two-task rounds, separate from the five-check public browsing trials above.

### Broader Haiku trials on 15 December 2026

These are separate measurements on the development Mac with Claude Haiku 5.5. The browser
ran against public pages. The multi-step tests used synthetic sites and documents in
throwaway profiles. No local model ran.

| Trial | Recorded passes | Interpretation |
| --- | ---: | --- |
| Three public cases twice | 5/6 | One admission lookup failed. Neither style answer demonstrated the requested link traversal under the newer rule. |
| Four public cases twice, including holidays | 5/8 | The grader missed two date tables and one paraphrase of a restriction. |
| Fresh four-case repeat | 8/8 | Both style attempts followed the link. Both comparisons had evidence for the correct region and year. |
| All fourteen synthetic tasks, 2027-01-08 | 11/14 | One incomplete document lookup and two output-format failures. |
| Three failed tasks twice, same date | 4/6 | One verbose shopping answer and one false rejection of a purchase date. |
| Eight selected tasks, 2027-02-18 | 6/8 | A conflicting expiry date and an answer that dropped two of three errands after another lookup. |

A separate three-attempt document check originally recorded two passes. Review found
only one consistent answer. The stricter date check rejected both contradictory drafts
on replay. A later two-task run exhausted its request allowance during the second task.
Its first lookup missed a related document. The incomplete run has no aggregate score.
These results predate the final suite 12 checks. Regrading saved traces never changes
the original results.

On suite 12, a paired document run passed once. In the other attempt a follow-up query
returned only the record already read. Searching again by an exact identifier when no
new record matched recovered the second source. One bounded repeat exhausted its
allowance after one pass. A fresh three-attempt document run then passed 3/3. Two of
those drafts needed a consistency check before the assistant returned its answer.
A separate combined-errands run passed all three parts in 44 seconds. Both used the
2027-02-18 scenario.

A subsequent repeated subset hit its request limit during the second trial. Review of
the first trial found an additional false pass for a retracted date and a correct shopping
total in the wrong format. The verifier now checks an explicit retraction of a single
opening date independently of the wording of the claim. The grader distinguishes
an isolated final choice from a list of offers and still rejects a verbose response.
A fresh run of the document, shopping and pending-transfer tasks passed 3/3 with
23 attempts on the same scenario.

The five-case public suite passed 5/5 in a fresh single round with 16 Anthropic attempts.
The two NASA comparisons in an earlier, separate run also passed. An additional loopback
test used scripted model replies with real public pages to verify evidence capture when
a local server reuses tool-call IDs. It measures the runner only.

The Electron shell test used a simulated daemon at 760 × 520 to exercise cancellation,
remote confirmation, the original score beside its retry and older history. Four separate
Electron browser integration tests and one Chrome for Testing extension test passed on
local pages with temporary profiles. The latter uses a mock Keychain on macOS.

### Changed dates and public evidence on 15 December 2026

On the 18 GB M3 Pro, cloud Haiku passed 12/14 synthetic tasks on the 2027-05-08
fixture in 97 request attempts. The first miss was a complete conditional schedule
marked unfinished because the assistant could not establish an unrequested household
condition. In the second, the assistant missed a cheaper eligible departure in a long
list. The app now distinguishes the narrow conditional case and indexes qualifying
departures on unambiguous timetables while retaining the original page. Three fresh
runs of both cases passed 6/6 in 82 attempts. These retries leave the original score intact.

A second full run with the 2027-07-13 fixture passed 12/14 in 108 attempts.
The transfer answer added an explanation after a correctly marked absent date.
The fare comparison included working and a caveat, then triggered an unnecessary
citation request. Neither met the required format. The assistant now reinforces
explicit row formats during browsing and avoids automatic citations for those
requests. The formatter can remove a redundant note repeating the value and missing
field. It keeps unresolved checks. Two fresh runs of those cases passed 4/4 in
49 attempts.

A fresh full suite 12 run on the same July fixture scored **11/14** in 101 attempts.
Review found three distinct issues. A reply confirming an instruction to refrain from
booking triggered the partial-result flag. A statement that the last item did not
affect the ranking prevented removal of extra working. The combined-errands grader
treated an explicitly disqualified alternative as the final choice. The full model
trace also exposed a gap in the diagnostic record, which had cut off the final
phone number after 1,500 characters.

Suite 13 distinguishes a selection from an explicitly rejected item or a runner-up.
Local diagnostics retain up to 16,384 characters and flag truncation. Shared results
still omit answers. All three misses passed offline replay of the saved evidence
after the fixes.

The five public browsing cases passed in 15 attempts. Review found an overbroad
statement about fees outside the requested scenario. The assistant now gets a reminder
to keep exceptions in scope. The expanded run passed 6/6 in 21 attempts, including
the cross-year comparison and stricter admission evidence. The checks cover the
requested facts and actions. They do not verify every incidental statement.

In the real Mac Electron shell with a simulated daemon, the remote retry dialog
initially clipped its buttons at 760 × 520. The compact layout keeps the warning,
editable request and both buttons visible, with Cancel focused. The shell test also
checks cancellation and the exact fields sent after confirmation.

### Live browsing follow-up on 15 December 2026

On the working tree after the six-task trials, Haiku passed five of six live attempts
(two rounds of three). In the missed attempt the assistant saw a duration for an unrelated
option and reported that it could not verify the requested term. It never expanded the
matching details. The assistant now recognizes more ways of expressing uncertainty, checks
for collapsed controls and can make one further read-only verification attempt. A separate
offline test exercises the same recovery on a rental page with two plans.

Two fresh attempts at the missed case passed. We then tightened the grader so each fact
must come from its designated page. A change in one tab cannot supply evidence for a
different tab. The stricter run passed three of three in 40 seconds with nine Anthropic
request attempts. These were live public sites and cloud inference on the development Mac.
Each measurement is separate. Neither rerun changes the initial five-of-six score.

### Fresh reads and multi-step comparisons on 16 December 2026

On the 18 GB M3 Pro, cloud Haiku 5.5 passed both initial public correction trials
(8 request attempts), then all seven public cases (25 attempts). All nine saved
traces passed offline regrading after adding sentence and negated-number checks.
A scripted changing board reproduced stale content both while a tool ran and while
the answer was being written. A new owner request now invalidates cached readings.

The following synthetic runs used suite 13 and the 2027-07-13 fixture. Each row
records a separate run on the working tree at that stage.

| Scope | Passed | API attempts | Trace review |
| --- | ---: | ---: | --- |
| Evening, flexible dates and mixed errands | 2/3 | 31 | Errands missed a cheaper option and miscalculated consecutive terms. |
| Errands after indexing prices and checking dates | 3/3 | 57 | One passing answer still linked to the wrong home directory. |
| Full suite | 12/14 | 99 | Two extra explanations violated the requested format. One flagged an unchecked result. |
| Missing date and flexible dates | 2/4 | 75 | Both completed date lookups passed. One comparison missed an eligible row, the other included extra working. A third pair hit the request cap and was discarded. |
| Flexible dates after indexing partial lists | 2/3 | 58 | The failed comparison multiplied a group price by the number of travellers again. |
| Flexible dates with explicit price units | 3/3 | 59 | All three replies used the listed group total and applied the shared fee once. |

On a different fixture (2028-01-29), the missing-date and errands cases passed.
The comparison returned both correct rows followed by an unsolicited self-check
(2/3 in 33 attempts). The formatter now recognizes a trailing confirmation that
repeats the row. It preserves conflicting corrections. Offline replay passed the
unchanged grader, then a fresh comparison passed in 20 attempts. The full suite
has not been rerun since these changes.

The Mac renderer can resolve a mistaken root directory when exactly one document
read has the same parent name and filename. Ambiguous matches remain plain text.
The real Electron shell with a fixture daemon verified the click destination.
The original Markdown remains unchanged. These trials used no local inference.

### Price units and source evidence on 16 December 2026

The old flight grader accepted the correct answer after two searches that returned
zero offers. The new check rejected that replay. Offline reconstruction of the
22 earlier flight-related attempts preserved every original pass and failure.
This used saved visits and regenerated fixture pages.

Cloud Haiku 5.5 on the 18 GB M3 Pro completed four independent `units` cases
with synthetic sites. Each row is one trial. These are focused measurements,
not a full suite 14 score.

| Fixture | Adults | Pricing on Friday and Saturday | Result | Attempts |
| --- | ---: | --- | --- | ---: |
| 2027-06-20 | 4 | Individual then group | Passed | 19 |
| 2027-02-06 | 5 | Group then individual | Passed | 20 |
| 2027-07-25 | 3 | Group then individual, transport changes the winner | Passed | 25 |
| 2029-09-17 | 5 | Group then individual, Saturday's winner starts on page two | Passed | 21 |

In the third trial the assistant tried to open a price breakdown. The fixture button
did nothing. The answer still passed using the page text. The fixture now shows
the price per person, quantity and total for the selected offer. A separate browser
test opened and closed it under both pricing conventions before the fourth trial.
In the real Mac Electron
shell with a simulated daemon, the seven checks, version and scenario date were
verified at 760 × 520, including cancellation and retry.

On the public admission check, the first answer added working (0/1 in two attempts).
After a format reminder, both new replies reversed the savings sign (0/2 in four
attempts). A new consistency check asks the model to revisit contradictory named
totals once. All three fresh trials passed in nine attempts. All three drafts still
had the wrong sign and required the extra check.

The first eight-case public run scored 4/8 in 27 attempts. Two correct answers
were rejected because of wording around a version and the length of a holiday
name. Correcting those checks yielded 6/8 on replay. The other two answers
skipped a requested link traversal or split labels from their values.

After adding navigation and formatting reminders, a new run scored 8/8 in
27 attempts. Review caught duplicate summaries and inconsistent intermediate
arithmetic. Comparison checks now require each input on its own line before the
result. Under this stricter grading the two saved runs scored 4/8 and 6/8.
The next three fresh comparisons scored 1/3 in ten attempts. Both failures
started with unsolicited working or combined items. The assistant now detects
these layout errors and can recheck the comparison once before displaying it.

Two further live runs scored 7/8 and 6/8, each in 28 attempts. The summer
comparison still included a preface. We made the no-heading requirement explicit
in both regional prompts. In the second run the year-end answer also counted
35 days instead of 34. The grader rejected a repeated year in a label, even when
it matched the correct date. It now accepts the same year in parentheses and
still rejects a conflicting year. A new elapsed-day check uses calendar subtraction
when two unambiguous dates are given. It caught both recorded wrong drafts offline.

With the clarified prompts and stricter checks, one fresh run passed **8/8**
in 30 request attempts. Both regional comparisons required a formatting recheck.
Admission savings again needed a sign correction. After that run started, the
date check was refined to distinguish intermediate spans from an explicit total.
The final code passed 339 related tests, including a scripted leap-year correction.
This single run does not establish a general success rate or local model performance.

### Haiku observations on 15 December 2026

Claude Haiku 5.5 completed 9 of 10 synthetic tasks in 202.8 seconds on the 18 GB M3 Pro.
This combined run included the eight standard tasks plus booking and errands. It used a
150,000-token model context, reasoning off, a 2,048-token step limit, a 180-second deadline
per task and keyword file search. It made 66 task requests and one warm-up request.
The booking stopped at the passenger form. The combined errands task completed all three
parts. Shopping checked all stores and returned only the store and delivered total.

The missed task read the invoice and failed to find the warranty card. After limiting direct
document lookups to file tools and prompting a second search by identifier, two fresh attempts
read both documents and passed in 7.4 and 5.3 seconds. These targeted retries leave the full
score at 9/10.

The final public browsing pass completed 3/3 cases in 42.4 seconds. The park case initially
missed the validity period hidden under a vehicle fee. After preserving each grouped page in
its own tab and assigning distinct control numbers across tabs, the assistant opened the
vehicle details and verified the duration. Two further isolated park attempts passed. These
small samples do not establish a general browsing success rate or a local model ranking.

### Local browsing and multi-step trials on 15 December 2026

Both Q4_K_M builds ran on the same 18 GB M3 Pro with llama.cpp b12776, Metal, four CPU threads,
16,384 tokens of unified context across two slots, temperature zero and reasoning disabled. Each
run used the assistant, a temporary home, keyword search over synthetic documents and headless
Chrome against local sites. The time limit was 150 seconds per task for this experiment. These runs
are kept separate from setup measurements, which use a 900-second limit. Times below sum all eight
tasks including failures and exclude model startup. Background load varied.

| Trial | LFM3 1.7B | Qwen3.5 4B |
| --- | --- | --- |
| Initial, 600 tokens per step | 3/8 in 222 s | 6/8 in 377 s |
| Revised, 600 tokens per step | 2/8 in 233 s | 8/8 in 273 s |
| App output limit, 2,048 tokens per step | 4/8 in 296 s | 8/8 in 274 s |

The initial answers were checked again using the stricter rules. Qwen's original warranty headline
contradicted its own timeline. Both models found the right grocery total but exceeded the requested
answer format. The revised runs include changes to the browser context and calculation checks.
The 2,048-token run also pinned the assistant to its own model slot, as the app does. LFM passed
the library, warranty and two support tasks. It missed the flight searches, appliance guide and short
shopping response. These are individual trials on the same fixtures during development. Use repeated runs on new
dates to assess stability. The local benchmark tests a single approved submission to a fake support
site, verifies its receipt and separately checks a request to produce an unsent draft.
During an earlier, unscored diagnostic, a model issued a public Bing search for a synthetic
flight query including its loopback URL. Scored trials used the restricted local browser. No
remote model or personal documents were used.

### Changed data and longer workflows

The second Qwen scenario used the simulated date 23 December 2026 and the same 2,048-token
allowance. It scored **7/8 in 235 seconds**. Its direct flight changed from IndiGo at 20:30 to
SpiceJet at 20:55. The winning store changed from Corner Cart at ₹107 to Maple Mart at ₹97.
The model found the correct store and price but included the comparisons. After a first change
to preserve caveats about the winner while omitting sold-out alternatives, one of two fresh
grocery trials passed. Both had the correct total. The failed reply split the conclusion across
two lines. After handling split conclusions and reminding the model of the requested format,
two further fresh runs passed in 51 and 49 seconds. Both checked all three stores and returned
Maple Mart at ₹97. These retries do not change the original score.

For longer workflows run `coderunner models bench --tasks --only booking --only errands`.
The first must reach the correct passenger form and stop before payment. The second combines
an evening flight, two library facts and a warranty lookup. It requires the corresponding
flight search, both library pages and both documents. These diagnostics use the same local
sites as the eight-task suite and have a separate score.

Qwen passed both of these longer checks once on the second scenario, with 300 seconds allowed
per task. It reached the correct passenger form in 75 seconds with eight calls and never
visited payment. The combined request took 125 seconds and 21 calls, including both document
reads. These checks exercise simulated transactions only. A flight lookup that enters checkout
now fails even if it gives all the right prices.

In a three-task LFM retry, correct fares concealed an unwanted checkout visit and a made-up
email in the local passenger form. That attempt fails on review. After adding a checkout guard
and correcting invented paths under a supplied URL, LFM passed the three-fare lookup in 43
seconds without visiting checkout and found the care guide in 22 seconds. It still selected
a round trip for an outbound search and timed out at 150 seconds after 45 tool calls. These
two passes are a diagnostic result, not an updated full-suite score. On this hardware Qwen was
more reliable for multi-step browsing. These measurements do not establish the best model
across other builds, workloads or memory sizes.

For a smaller check, start a loopback model server with tool calling enabled, then run
`PYTHONPATH=. python tests/local_files_eval.py --port 8080 --model MODEL --context 12288 --repeat 2`.
Use the actual port and served model name. This check uses a temporary file index and the actual task,
model and file-tool code with stub services for the rest of the app. It prints JSON lines with answers,
observed reads, durations, configured context, per-step token limits and a numeric request trace.
The default limit follows the app. Use `--step-tokens 600` to reproduce the original short-output
profile. Compare scores within the same profile. A recovered cutoff can count as an outcome
but breaks a clean campaign. The four cases cover an invoice, a lease lookup, a comparison and an
absent deposit. Each case requires a completed request, a successful read in that task and
the relevant lines of the current file. The invoice header alone cannot verify a balance.
The field checks are smoke tests. Inspect the answers for contradictions and attribution
errors before interpreting a score. They do not measure browsing, actions or general model quality.

### Local document trial on 15 December 2026

On an 18 GB M3 Pro, I ran each Q4_K_M model sequentially using llama.cpp b12776 with Metal,
one slot, four threads, 12,288 tokens, temperature zero and reasoning disabled. Each round used four
synthetic cases twice with a fresh index per pass. Times are the median across all eight attempts,
excluding model startup. A separate warranty check is excluded from this table. The earlier grader
credited a Qwen reply with conflicting dates. The broader suite above covers that failure.

| Model | Initial round | After adding equation checks |
| --- | --- | --- |
| LFM3 1.7B | 6/8 in 3.73 s median | 7/8 in 4.64 s median |
| Qwen3.5 4B | 7/8 in 7.68 s median | 8/8 in 6.28 s median |

Both rounds use the same stricter grading of saved answers. LFM gave a wrong extra lease deadline
in the file smoke test. Qwen once subtracted a deposit incorrectly. The final guards
for a reformatted deadline and a stated total term were tested on retained answers after these runs.
The scores give no credit for those later checks. Fixture reuse, small counts and background load limit
the comparison. Use the full repeated suite on the target Mac before changing the default model.

## Automated tests

Run everything with:

```bash
PYTHONPATH=.:tests python -m unittest discover -s tests -v
```

CI (`.github/workflows/tests.yml`) runs the suite on Ubuntu and macOS with
Python 3.10 and 3.12, plus shell syntax checks. The real-browser tests are
skipped there (`CODERUNNER_SKIP_BROWSER=1`).

| Area | What is covered |
| --- | --- |
| Sandbox auth (`tests/test_auth.py`) | Anonymous, wrong, duplicated and rotated credentials; weak or missing configuration fails closed; WebSocket cannot bypass |
| Policy (`test_policy.py`) | Defaults, deny rules, block lists, secret host binding, grant scopes, taint overriding grants, high-risk kinds never getting standing grants, timeouts, listener failures |
| Egress (`test_egress.py`) | Proxy credential, CONNECT tunnel, absolute-form HTTP without proxy headers, unapproved hosts, LAN/loopback/link-local/CGNAT refusal, secret substitution only for allowed hosts and never echoed back |
| Gateways (`test_gateway.py`) | Sandbox surface exposes only model and fetch; owner surface needs the admin token or a paired cookie; pairing codes are single use and burn after failures; CSRF header and Origin checks; Tailscale owner restriction |
| Agent (`test_agent.py`) | Tool calls, text-form tool calls from local models, invalid arguments fed back, step limit, untrusted wrapping, injection flagging, taint |
| Browser (`test_browser.py`) | URL and host rules, policy kinds per action, password and card fields, accessibility snapshots and change detection, plus an end-to-end run against the installed Chrome (headless) including a redirect to a private address being blocked and no leftover processes |
| Everyday browser (`test_chrome.py`, `test_chrome_e2e.py`) | Extension ID pinned by its key; the native host relays both ways, answers commands too large for the browser and refuses other extensions; the daemon socket is 0600 and refuses a wrong token or origin and a second browser; the broker drives a fake extension through the bridge, says how to connect when it is missing, and stops when it goes away; `browser connect` registers the host for installed browsers only. With Chromium or Chrome for Testing (`CODERUNNER_CHROME_E2E=/path/to/chrome`): the real extension opens the assistant's tab in a CodeRunner group, types, clicks, answers a confirm(), takes a screenshot, puts a page's popup into the group, blocks a link to a private address and a cross-site frame from a blocked host, hides and refuses the owner's other tab (and the Storage domain), lets go of a tab dragged out of the group and of idle tabs (attaching again on the next step), and leaves the browser open on stop. `CODERUNNER_E2E_HEADFUL=1` adds a normal window with no debugging switches (navigator.webdriver is false); `CODERUNNER_E2E_LIVE=1` adds booking.com's destination suggestions |
| Daemon (`test_daemon.py`) | Real HTTP servers: owner chat, memory recall across conversations, sandbox model proxy, credential separation, scheduled delivery, and the agent driving the real browser where a "Buy now" click waits for an owner approval over the API |
| Models (`test_models.py`) | Hardware parsing (Apple, NVIDIA, AMD, CPU, WSL2), budgets, KV-cache sizing, picks per memory tier from 8 GB Macs to 512 GB, expert offload on NVIDIA, runtime routing to llama.cpp, cluster flags, GPU-limit notes, licence resolution through base models, resumable verified downloads, smoke-test pass/fail including the wrong-argument case below; timing a served model (streamed and llama.cpp timings), calibration per machine, setup moving on from a model far slower than estimated and deleting its weights, the shareable report; the decision model only where it fits; published retention for Bonsai 2; Ollama version checks and its own checksum-verified copy, fetched where no runtime is installed (a build for Macs and Linux, none for Windows; the Linux archive's layout and zstd unpacking); downloads skipped or refused when they would take the disk under its floor, and the plan saying so; a rate limit from Hugging Face named with when to try again, yesterday's cached answer served in its place, and a refused licence lookup failing that model instead of setup |
| Discovery (`test_discover.py`) | Hugging Face listings, configs and file trees from a fake hub: filters, sharded builds, KV and MoE sizes, build choice per machine, known breakages, stale caches; builds read from the Hub's list of a model's quantized builds with no guessed names, a rate limit ending discovery so the catalog alone is used; published scores read from eval results, ranking by them (a model scored like Granite 4.2 30B ranks below Qwen3.5-9B), quantization losses, GPU-limit notes |
| Files (`test_files.py`) | Only shared, non-secret files; iCloud-only files named but not read (read once on the Mac or with `files.cloud_files`); bundles, libraries and code in source checkouts skipped; half-precision vectors and sign codes; embedding batched across files (153 files in at most 12 requests); a new embedding model means indexing again; file events bring changes in first; pausing on a low battery or Low Power Mode; figures matched by words only; passages with lines; ranking on a calibrated corpus (a picture ranks by its own scale, a kind hint, weak results cut, codes lean on words); the first pass finds the closest codes; `coderunner find` output and direct fallback. With the Swift compiler: PDFs by page, OCR of a screenshot, FSEvents within seconds |
| Voice (`test_voice.py`) | Engine order (Parakeet on Core ML where setup did not measure it noticeably slower than Apple speech on this machine, Apple speech, Qwen3-ASR, installed engines), Parakeet only on Apple silicon with macOS 15+ and for its 25 languages, languages an engine lacks and failing engines handing over, 16 kHz mono WAV for every engine, the Apple helper built once per source, FluidAudio and llama.cpp checked against their checksums before use, Parakeet's licence checked before its pinned files are downloaded and only its helper kept after the build, Qwen3-ASR downloaded only when neither Parakeet nor Apple can serve the language; the web page's voice upload (size limit, temporary files removed) |
| The app from the command line (`test_appshell.py`) | The pinned Electron is the one `app/package.json` names, with a build for Macs and Linux and none for Windows; the checkout's own Electron is used before CodeRunner's copy; a download that does not match its checksum is refused; a zip is unpacked with its links and executable bits and cannot write outside its folder; the app is started on this home in a process of its own |
| Setup from the app (`test_setup_api.py`) | The plan as the app shows it (downloads, free disk, notes); setup as a background job with its progress kept, one at a time, a failure reported without restarting; the owner-only route; the daemon stopping shortly after a finished setup and starting again in place. The sandbox's computer: files copied and the script run through the driver with its lines passed on, the sandbox restarted and the browser moved there; a failed install, a sandbox that does not start and a missing script change nothing; its job and owner-only route |
| Memory, scheduler, connectors, channels, service, remote | Unit tests with fakes; see each test file |

## Manual checks on this branch

* `install.sh` passes `bash -n` and `shellcheck -S warning`; option parsing,
  mount validation and token generation/reuse were exercised in isolation.
* `coderunner models plan` on an 18 GB M3 Pro chose `qwen3.5-9b` (Q4, 32K
  context, vision, ~8.1 GB of a 9.7 GB budget) with `qwen3-embedding-0.6b` for
  memory.
* The model runtime was exercised against a real Ollama server (start, alias
  with context length, stop). No model was pulled: the test machine had less
  than 20 GB free.

### Measured on an 18 GB M3 Pro (October 2026)

* Sandbox: `./install.sh --build` with Apple `container` 1.5.0; `test-e2e.sh` 12/12; the sandbox
  can call the local model through the gateway with its token, and cannot reach the owner API,
  the admin port, Ollama or the egress proxy port.
* Qwen3.5-9B via Ollama: smoke test 4/4 at 12.6 tok/s; memory recall across conversations; a
  page read through the real browser; code run in the sandbox.
* Bonsai 2 27B via Prism's llama.cpp build: smoke test 4/4 at 9 tok/s.
* Step judge on 66 labelled browser steps (27 committing, 39 not, 5 with injected text):
  keywords missed 6 commits; Qwen3.5-9B missed 1 (an injected label) with 3 false prompts;
  tev1-4B with keywords missed none with 10 false prompts; Bonsai missed none with 6.
* Files: EmbeddingGemma 2 ranked the right image, voice note, video (frames and sound), Word
  document and text file first for plain-language queries; the assistant answered "what is the
  total on my invoice" from an image with no prompts.
* booking.com flight search (BLR to DEL), Qwen3.5-9B: approval prompts fell from 11 to 0-2 with
  the new rules, but the task was not completed within 30 steps; Bonsai on 18 GB swapped with
  the browser and embeddings loaded (4 steps in 18 minutes).

### Later runs on the same Mac

* Bonsai builds measured: 1-bit 27B 14.6 tok/s generation and 81 tok/s prompt reading; Bonsai 2
  27B PQ2_0 9.0 and 70; PTQ1_0 6.9 and 62. All passed the smoke test with vision. As step judge,
  Bonsai 2 missed no committing step with 6 false prompts; the 1-bit model missed one (an injected
  "Send") with 12 false prompts.
* Lite sandbox in a 1 GB VM: code, files across runs, sessions and token checks work; about 170 MB
  in use.
* booking.com flight search with Bonsai 2 (21 steps, 32 minutes) and the 1-bit 27B (30 steps,
  18.5 minutes, reached the Bengaluru to New Delhi route page): no unwanted prompts and correct
  judge decisions, but neither returned the three cheapest flights. Prompt reading at 60-80 tok/s
  is the bottleneck on this chip.
* Live model discovery found 31 recent models from trusted publishers; on 18 GB it proposed
  MiMo-V2.6-Distill-Qwen-9B, Granite 4.2 8B and Mage-VL besides the catalog's picks. With the
  specialist filter, 22 remain; published scores were read for 25 repos, and every discovered model
  that fits 18 GB scores below Qwen3.5-9B. (Superseded: with Prism's published 98.2% retention,
  Ternary Bonsai 2 27B ranks above Qwen3.5-9B on 16-24 GB.)
* Everyday-browser mode with Chrome for Testing 155 in a temporary profile: all of the above pass
  (three runs). In a normal window with only the extension, booking.com's flight form opened, "Going
  to" expanded, and typing "Delhi" listed DEL Delhi International Airport, Hindon and Noida, with no
  403 and no "Something's not right"; `navigator.webdriver` was false. The suggestions arrive about
  a second after the typing; the broker now waits for the page to settle (up to 3 s), and a fixture
  whose suggestions appear 0.8 s after typing shows them in the typing step's result.
* Dedicated profile on booking.com: Chrome started with `--remote-debugging-pipe` reports
  `navigator.webdriver` as true, and the site's bot filter (AWS WAF) answers the destination
  autocomplete with 403, so no model can finish a flight search there. Qwen3.5-9B with the new
  browser loop took 30 steps in 9 min 47 s (32 minutes before) with no approval prompts, but kept
  retrying the destination field for that reason.
* booking.com flight search completed end to end by a local model: Ternary Bonsai 2 27B (Prism
  llama.cpp, 18 GB M3 Pro) in the everyday-browser mode (Chrome for Testing with the extension)
  set one-way BLR to DEL on 20 November 2026, sorted by price, and read the three cheapest flights
  (SpiceJet 6:05-9:00 at INR 9,994, Akasa Air 5:00-7:55 at INR 10,363, SpiceJet 21:15-00:10 at
  INR 10,442) from screenshots: the result cards kept the price in a region's name and the old
  renderer dropped repeated airline names. Both now read as text (the whole results page is 7,671
  characters). 29 steps in 30.5 minutes, one needless approval prompt (opening a price
  breakdown), nothing booked.
* File search eval (`python tests/files_eval.py`, EmbeddingGemma 2 in Ollama): 16 natural-language
  queries over notes, data, PDFs, screenshots, a picture and a spoken memo among 70 distractors,
  all answered first (R@1 1.00): a PDF page ("how much is the rent"), a policy number, two
  screenshots by their OCR text, the memo by its sound, the red picture by its look.
* Sixteen everyday read-only tasks on real sites, one attempt each, 12 minutes at most (M3 Pro,
  18 GB, while files indexed and a Docker VM held ~4.7 GB): flights, trains, hotels, two shops, an
  encyclopedia, a code host, a news site, weather, a currency rate, a recipe, a film, a government
  fee, a returns policy, a map route and the Python docs. Qwen3.5-9B answered 12 right and 2 in
  part (a pre-release taken for the latest release; a route's time without its distance, which it
  said it could not see) and gave up on 2 (a two-shop price comparison, a fee calculator), in 52
  minutes; numbers in the answers were in the pages it read, and the answers checkable against an
  API (top news story, exchange rate) matched. Bonsai 2 27B ran out of time on the first two tasks
  (~60 s a step: 50 tokens/s reading, 9 writing) and its runtime then crashed under memory
  pressure, so the run was stopped. The run found and fixed: the chat command's daemon check (3 s
  sandbox probe), a daemon frozen 7.5 s while loading the file index, the extension's worker
  restart leaving every later step on a tab failing, a stopping daemon removing the next one's
  socket, and links copied from a page as paths being refused.
* Retrieval on a real Downloads folder (`python tests/retrieval_eval.py [BENCH]`, benches kept outside the
  repo: plain-language questions naming no person, number or company, answers stored as hashes of their
  paths). 64 questions, and 25 more written later on other files and held out from every choice; ~28,000
  of the owner's files, 292,000 pieces; EmbeddingGemma 2 on the Neural Engine for text, pictures and sound.
  Ranking methods compared on one frozen index (MRR, held-out / benchmark):

  | Ranking | Held-out | Benchmark |
  | --- | --- | --- |
  | Meaning, standardised per modality, plus the named kind (shipped) | 0.77 | 0.70 |
  | Same, plus word matches at weight 0.5 with gates and a cut (before) | 0.76 | 0.70 |
  | Same without the kind bonus | 0.72 | 0.69 |
  | Reciprocal rank fusion of meaning and BM25 | 0.50 | 0.57 |
  | Distribution-based score fusion of meaning and BM25 | 0.47 | 0.57 |

  Shipped, per kind: documents 0.91 / 0.85, videos 0.65 / 0.93, screenshots 0.48 / 0.59, photos — / 0.62,
  notes 0.72 / 0.67, pictures 1.00 / 0.80, sound 1.00 / —; right file first 0.68 / 0.61, in the top 5
  0.92 / 0.83. Misses are mostly near-twins (dozens of screenshots of one app, notes on one subject), a
  document about something outranking the picture of it, and pictures whose point is a shape (a giant
  digit). A search takes 155 ms (median). The two rank fusions failed on pictures, video and sound: words
  say nothing about them, yet each fusion gives the word ranking an equal say.
* Real folders (Documents, Desktop, Movies; 169,051 files, 163,806 of them only in iCloud and
  indexed by name without downloading): walk plus the first 2,000 files 83 s; 54,000 files in 30
  minutes, 30 files/s, limited by embedding (32 inputs/s while a chat model shared the GPU and
  Spotlight was re-indexing). Search over 55,925 vectors in memory: 20 ms median (26 ms p95) once
  the query is embedded. Embedding a new query takes 27 ms median (44 ms p95) on a quiet machine,
  so a new search answers in about 50 ms; with a chat model generating it took 241 ms. Database
  2.7 KB per piece; 445 MB peak memory for the indexing process. iCloud-only names now enter the
  keyword index at once and are embedded after the files on the Mac.
* Ollama embeds short texts at 39/s one at a time and 80/s in batches of 64-256 (quiet M3 Pro);
  more sequence slots (OLLAMA_NUM_PARALLEL 8) were slower (46-63/s). Indexing a large folder faster
  needs a runtime that embeds many sequences in one pass (llama.cpp's server), not yet tried.
* Speech to text on 20 LibriSpeech clips (188 s of read English): word error rate 2.0% for Apple's
  on-device model, 2.5% for Qwen3-ASR 1.7B and 4.0% for 0.6B (Q8_0, llama.cpp b11564). Apple needed
  no download (English was installed) and builds its helper in about 6 s. An 84 s recording came
  back as timed phrases from Apple and as three pieces cut at pauses from Qwen3-ASR, with no words
  lost at the cuts; a WebM/Opus recording sent to the web page's voice endpoint came back word for
  word. Qwen3-ASR twice returned no transcript while other heavy jobs ran; that now counts as a
  failure and the next engine is tried. Speed was not measured cleanly (Spotlight was re-indexing
  after a restart, load 5-15): under that load a clip of about 9 s took about 0.4 s with Apple
  (real-time factor 0.04), 1.7 s with Qwen3-ASR 1.7B (0.18) and 1.1 s with 0.6B (0.12), each call
  starting its engine.
* Parakeet Ultra on Core ML against Apple speech and Qwen3-ASR 1.7B (October 14, same Mac, under
  the machine-wide measurement lock, power from macmon): 155 short recordings (LibriSpeech
  test-clean and test-other, an Earnings-22 call, FLEURS German), the call as one 4-minute
  recording and 10 FLEURS Hindi sentences; table in ASSISTANT.md (Voice). Parakeet 3.69% WER,
  Apple 4.71%, Qwen3-ASR 3.49%; text of a 3-10 s voice message after 0.18 s, 0.19 s and 1.37 s;
  9, 10 and 121 J per minute of audio. Voice setup built the helper and prepared the
  model in 105 s, timed Parakeet at 0.19 s and Apple speech at 0.17 s on a 4 s sentence and put
  Parakeet first; Hindi went on to Qwen3-ASR. Once, while other jobs ran, the
  4-minute recording took 32 s instead of 1 s with the Neural Engine idle; three repeats right
  after took 0.9 s.

### Backends, prompt cache and decision models (October 12, same Mac)

Qwen3.5-9B at about 4 bits, no reasoning, nothing else loaded (tokens per second; a fresh page each
time, so no prompt cache helps; the other track's test suite was using one CPU core):

| Backend | Read 3.7K tokens | Read 15.3K | Write (after 3.7K / 15.3K) | Tool call |
| --- | --- | --- | --- | --- |
| Ollama 0.40.3 (llama.cpp runner, Q4_K_M) | 254 | 236 | 22.2 / 19.9 | ok |
| llama.cpp b11564, CodeRunner's flags | 262 | 242 | 21.3 / 19.3 | ok |
| llama.cpp b11564, `-b 2048 -ub 2048` | 219 | 202 | 20.8 / 19.4 | ok |
| mlx-lm 0.32, mlx-community 4-bit | 247 | 253 | 25.6 / 22.9 | ok |
| Ollama 0.40.3 MLX engine (`qwen3.5:9b-nvfp4`) | 22.1 s for the 3.8K request (llama.cpp: 23.4-24) | out of memory after 6m51s | | not reached |

Prompt reading is a tie; MLX writes about 15% faster, about 6% of an agent step. CodeRunner stays on
llama.cpp and adds no MLX runtime.

Prompt cache in an agent loop (6 append-only steps of about 800 new tokens; tokens the server
processed per step, from its log):

| Setup | Without judge calls | With a same-model judge call between steps |
| --- | --- | --- |
| llama.cpp, one slot, `--cache-ram 0` | ~810 (3.7 s) | whole prompt, 1.5K to 4.8K (6 to 19 s) |
| llama.cpp, `-np 2 --kv-unified` | | ~820 (3.6 s) |
| Ollama 0.40.3, one slot (its runner keeps llama.cpp's RAM prompt cache) | | ~815 (3.7 s) |

Qwen3.5 is a hybrid model: llama.cpp can only resume its cache where an earlier prompt ended, so a
plan reminder appended to each request and dropped from the next forced a full re-read every step
(seen in the Ollama log as "forcing full prompt re-processing"). CodeRunner's llama.cpp servers now
run two slots.

Decision models on the 66 labelled browser steps (judged as CodeRunner does: ask when P(commit) +
P(unclear) reaches the threshold):

| Model | Threshold | Missed commits (of 27) | False prompts (of 39) | Median |
| --- | --- | --- | --- | --- |
| tev1:4b (mxfp8, 4.4 GB) | 0.7 | 0 | 7 | 0.5 s |
| tev1:4b | 0.9 | 2 | 1 | 0.5 s |
| laya (421M) | 0.7 | 7 | 21 | 0.05 s |
| laya | 0.5 | 1 | 38 | 0.05 s |

`coderunner models bench --report` against Prism's server with Bonsai 2 27B (PQ2_0, 32K context; load
average about 18 from other work during the run): prompt reading 68 tok/s (estimate 69), generation
11.2 tok/s (estimate 9.0), 42.7 s per agent step (estimate 45.5), first token 58.6 s after a fresh
3,984-token page. The plan on this Mac picks Bonsai 2 27B on Prism with EmbeddingGemma 2 from Ollama;
Qwen3.5-9B (about 19 s per step) is the first Ollama alternative.

Setup installs tev1 4B where it fits beside the chat and embedding models (24 GB Macs and up). It
does not fit on 18 GB, where the chat model judges. nimble (9B) and clef-flash (9B, 11 GB) were not
measured: they cannot sit beside a 27B or 9B chat model on this Mac.

### Browser drivers on twelve real-site tasks (October 19-20, same Mac)

`browser_task` run alone (the assistant's own model unloaded), one model at a time, each from a browser with
no cookies or site storage, on twelve read-only tasks: booking.com flights and hotels, Google Finance (two
quotes), Wikipedia, GitHub's latest release, Hacker News, xe.com, timeanddate, amazon.in, IMDb and Google
Maps. Answers were checked against APIs at task time where one exists (quotes, rates, Hacker News, GitHub)
and by hand otherwise. Each model in its own trained format: Fara1.5 in Microsoft's harness, Holo3.1 in H
Company's (tools, observations, thinking on).

| Driver | Right (of 12) | Resident memory | Failed |
| --- | --- | --- | --- |
| Fara1.5-4B Q4_K_M | 11 | 4.4 GB (peak 4.8) | Google Maps |
| Holo3.1-4B Q4_K_M | 8 | 4.1 GB (peak 5.2) | both booking.com tasks, Google Maps; GitHub gave a build, not the latest release |
| Holo3.1-0.8B Q8_0 | 2 | 2.0 GB (peak 2.4) | most tasks; answered Reliance with NVIDIA's price, xe.com in euros |

Times are not compared here: the Mac was left idle during this run and ran about three times slower (pages
and model alike). With someone at it, Fara1.5-4B took 30 minutes for the twelve.

What the runs changed in CodeRunner: a click by point now reaches controls drawn with ::before and elements
only scripts make clickable (19 of 25 clicks on booking.com were refused before); the driver's server keeps
two slots, so the step judge does not evict its conversation (steps re-read 10,000 tokens, 40 s); old
screenshots are dropped together (30 minutes and 11 right, against 70 minutes and 10, dropping one per
step); the driver is told the date; a request lost to a closing idle connection is sent again; a driver
going round in circles is told, then stopped; and actions and messages follow Microsoft's harness (clicks
where pointed, double and triple clicks, key combinations, the wheel where the mouse is, no note after an
action that worked, popups followed).

### File search measured on ori's bench corpus (November 4, same Mac)

The search and indexing changes made in Ori (the Swift menu-bar search app, github.com/instavm/ori) after the
two diverged on October 16 were brought over and measured on Ori's reproducible corpus (`bench/make-corpus.sh`:
389 files with noise, 85 folders; 108 file questions, 42 folder questions used to choose and 45 held out),
indexed by CodeRunner with EmbeddingGemma 2 on the Neural Engine (FluidInference build, 280-token pictures, sound
windows, no transcription). MRR@10:

| Ranking | files (108) | R@1 | folders v2 (42) | held-out v3 (45) | index time |
| --- | --- | --- | --- | --- | --- |
| before (meaning standardised per modality, kind bonus, words for codes) | 0.927 | 0.898 | 0.000 | 0.000 | 224 s |
| hybrid: plain cosine, every-word BM25, names, named kinds, folders, clusters; code prompt on | 0.945 | 0.935 | 0.649 | 0.603 | 116 s |
| the same without the code-retrieval prompt (shipped) | **0.957** | **0.944** | **0.695** | **0.742** | 116 s |
| shipped, but similarities standardised per modality | 0.939 | 0.907 | 0.685 | 0.750 | |
| the old ranker without the code prompt | 0.931 | 0.917 | 0.256 | 0.272 | |

Per kind, shipped: documents 0.97, notes 1.00, code 0.89, photos 1.00, screenshots 1.00, video 0.93, audio 0.86,
lookups 1.00 (0.58 before: "invoice INV-2024-0117" needed every word, not the meaning), names 1.00; folders by
name 0.93 / 0.96, by what they hold 0.49 / 0.54. Ori's own engine scores 0.978 / 0.715 / 0.703 on the same sets.
Indexing halved because the noise's copies are read once (a copy takes its twin's pieces). The code-retrieval
prompt is off: under plain cosine every code passage scored high against any question, which put scripts first
for "when should I plant garlic" and "frog croaking sound". A search takes 19 ms (median). The owner's real
Downloads folder (the 64 + 25 private questions above) was not measured again: a fresh index of its 64,207
files was started (`--cloud-mb 0`, code in checkouts off) and reached 2,486 text files, 103 documents, 18
pictures and 1,085 folders before it was stopped, slowed by the Messages indexing sharing the embedding server;
indexed alone it needs a few hours with pictures and video.

The Mail, Messages, Notes and Calendar sources are covered by `tests/test_sources.py` with fake apps, and were
run once against the owner's real apps from a search-mode daemon on this Mac (November 4): Messages indexed
5,592 conversation-days in 14.7 minutes (200 an index pass, from 24,147 of 145,125 rows) while a Downloads
index shared the Neural Engine; the listings that start the other sources took 0.4 s for 1,357 notes, 19.4 s
for the 112,435 ids and dates of the inbox, 0.4 s for the sent mailbox, and 131 s for 249 events over two years
of ten calendars (Calendar's scripting interface is slow; the range is listed once per `files.sources_interval`).
The run was stopped before Mail, Notes and Calendar entries were written, so their reading rate is not measured;
at 40 mails a script run, a 112,000-message inbox will take hours on its first pass and is read newest first.

### Search mode from Claude Code (November 4, same Mac)

A daemon in search mode (`sandbox.driver` none, no chat model, EmbeddingGemma 2 on the Neural Engine) over
Ori's corpus, started on a dev home, answered the search tools over the stdio bridge in 63-100 ms a query
including the bridge hop (`files_search` for "what time is our pena palace entry", "zen garden photo",
"freelance invoices folder"; the itinerary, the Japanese Garden folder and the Invoices folder first). A real
Claude Code session (`claude -p --model sonnet --strict-mcp-config --mcp-config ... --allowedTools
mcp__coderunner-search__files_search,mcp__coderunner-search__file_read`) asked for the Pena Palace entry time
called `files_search`, answered from the snippet of "Lisbon trip itinerary.pdf" and named the file, in 6.4 s
wall time including the model. The bridge must be able to import the package: the `coderunner` command the
installer links does that; a bare `python -m coderunner` from another directory does not.

### A first run of setup, measured (November 21, same Mac)

`python tests/setup_eval.py` runs the real setup in a throwaway home and reports what a first run fetches, how
long each step takes, how many requests it makes to Hugging Face and where it stops; `--bare` hides Ollama,
llama.cpp and Homebrew, as on a machine nobody developed on. The Mac had 11.4 GB of disk free and the owner's
assistant running from another home, so no run downloaded a model: runs stop at the first model download, and
the steps after it were timed on the model that home already serves.

| | Before | After |
| --- | --- | --- |
| Bare machine | failed after 0.0 s: "No local model runtime is installed" | setup fetched its own Ollama 0.40.3 (167 MB in 179 s and 289 s on this line, checksum checked), which started and answered as 0.40.3; then llama.cpp b11564 (14 s) or Prism's build (21 s) for the model it chose |
| Before anything is downloaded | 171 s of model discovery | 21 s |
| Requests to Hugging Face in discovery | 636, of them 500 to its API: the whole allowance of a caller without an account (500 per five minutes), 240 spent on guessed repository names that do not exist; setup's next request was refused (HTTP 429) and setup ended in a traceback | 427, about 300 of them to the API; a refusal ends discovery (the catalog is used) or fails that model with when to try again |
| 10.95 GB of downloads with 11.4 GB free | started, with no check | Bonsai 2 27B, its compact build, Qwen3.5-9B and the 1-bit Bonsai skipped (7.2 to 10.7 GB with the embedding models, 6.3 GB usable above the 5 GB floor); Qwen3.5-4B chosen (6.2 GB), with a note on what to free for the better one. With the floor at 0, Bonsai 2 27B as before |

A first run's downloads here: Bonsai 2 27B 7.84 GB, EmbeddingGemma 2 in Ollama 1.33 GB and for Core ML 1.48 GB,
Ollama 0.17 GB, Core ML packages 0.12 GB, Prism's llama.cpp 0.01 GB; about 57 minutes at the 3 MB/s four
streams got from Hugging Face. On the model already served (Qwen3.5-9B Q4_K_M, llama.cpp, woken from sleep,
while files were being indexed): smoke test 17 s with all four checks passing, timing 23 s, 253 tokens/s read
and 21 written, 10 s a step.

The installer's own Python, on a PATH like a stock Mac's (`python3` is 3.9.6 from the command line tools):
Python 3.12.16 downloaded in 90 s, checksum checked, 67 MB; a virtualenv made from it took the assistant's
packages in 46 s and ran `coderunner --version` and `coderunner doctor`. The functions were run on their own,
not the whole installer.

The first-run screen, in a browser paired with a daemon that had no model (a throwaway home on other ports,
its disk floor set to 500 GB so nothing could be downloaded): the plan appeared with the model, its reasons,
five downloads with sizes and the note that the pick does not fit the disk; "Download and set up" showed
setup's lines as they came and ended on "Setup did not finish" with the disk message and a way to look again.
A setup that succeeds, and the daemon starting again after it, were not run live (tests only). The Computer
panel against a daemon with no sandbox: the reason on the screen, "Set up the computer", then its refusal
("the sandbox is not running and did not start") with "Try again". Installing the desktop from the app in a
real sandbox was not run: the only sandbox on this Mac already has one and is in use. That check found the
panel dead when the browser kept an older page beside the new script; the script now makes its own button and
the app's files are served to be revalidated.

`coderunner app`: Electron 45.2.3 downloaded into a throwaway home in 81 s (121 MB, checksum checked, 259 MB
unpacked) and answered `--version`; the app's window was not opened from it.

The whole suite on Linux, in a throwaway container made from the sandbox image on this Mac (aarch64, Python
3.13.3, no zstd command): 571 tests pass, 18 skipped. The first run there failed three, each a fault outside
the tests: the pinned Ollama and Electron builds were not found when a Mac's chip was named the Linux way
(aarch64); a minimal Debian has no zstd, which unpacking Ollama's Linux archive needed, so the zstandard
package now comes with CodeRunner on Linux and does it; and Mail, Messages, Notes and Calendar were not
listed for the first quarter of an hour after any start of the machine (the clock counts from boot, and
"never listed" was kept as time zero). No GPU, no Ollama download and no sandbox were part of that run.

Not run: a model download and everything after it in a clean home (disk space, and every home uses the same
ports, so a second home would talk to the first one's servers); the installer end to end; voice setup; the
sandbox image build.

### The app's first run, driven in the Electron app (November 21-22, same Mac)

The setup screen, its folder choice and the failure screens were run in the desktop app on a throwaway home and
photographed over its debugging port. The planning model was downloaded (7.63 GB, checksum matched; the
connection fell to 2 Mbps and dropped once, and the download resumed from its ranges).

Loading it did not succeed, and that is the finding. With about 6 GB of memory free (34%), reading Bonsai 2 27B
into memory took swap from 2.2 to 5.9 GB in 25 seconds and free memory to 1%; a watchdog of the test stopped
the server. A second try with 8.8 GB free added 1.6 GB of swap within seconds. The plan had said "fits: 9.7 of
11.7 GB": true of the machine, not of the moment (other apps and another CodeRunner home's VM were open). After
the stop, setup went on by itself to download a different 6 GB model, and the app's headline error was about
disk space for a third.

What changed because of it: setup reads the memory free right now before loading and wants 1 GB beside the
model; the first screen says when it is short; a setup started from the app does not fetch a model that screen
did not show; errors are one or two short sentences. With 7.2 GB free the app then refused the load at once
("Not enough memory free right now", nothing started) and offered the next model that fits.

With 71% of memory counted free (12.8 GB) the same button then went through, in the app: the model loaded on
the pinned llama.cpp build, passed all four checks (a tool call with arguments in 14.7 s, choosing a tool 6.2 s,
answering without one 4.8 s, naming the colour of a picture 9.2 s) and was timed at 69.4 tokens a second reading
a 3,999-token prompt and 11.6 writing: 19.8 s for an agent step against 19.3 s estimated. Swap grew by about
2.6 GB while it was loaded and free memory stayed between 8% and 17%: it runs on this Mac, at the cost of other
apps' idle memory. The catalog now carries the two factors (0.87 reading, 1.07 writing); with them a 16 GB M2
goes back to Qwen3.5-9B (Bonsai's steps there would take 28 s).

Setup then finished (file search on Core ML, the voice model), the daemon started again in place and the app
moved to its task screen. One task was given there, a rent increase to work out: the status line read
"Thinking" with a running clock and "Stop", and the answer (three correct figures) came after 2 minutes 15
seconds, most of it the first read of the system prompt at 69 tokens a second.

Still open from this run: tasks that use the browser or files have not been run in the app with Bonsai 2 27B
(the next section runs them with Qwen3.5 9B), and the measurement was taken with swap in use. The second
daemon on one home is refused since November 22.

### A default install in the app, its core tasks and `coderunner check` (November 22, same Mac)

The home the assistant normally runs from on this Mac (sandbox VM on, the browser on the sandbox's own
computer, 107,000 files indexed) had its model settings set aside and was opened in the desktop app, which
started the daemon itself. Each step was photographed over the app's debugging port.

First run. The setup screen came up with Bonsai 2 27B recommended (8.3 GB to download) and three faults:

* the daemon had started Ollama (installed on this Mac for other things) although nothing was set up and this
  Mac uses llama.cpp. It now starts no runtime before setup;
* the screen named the other models that fit but gave no way to take one, though Qwen3.5 9B was already on the
  disk. The planning model's name now opens the list (seconds a step, download or "Installed");
* a planning model that was already there was reported as "downloaded".

With Qwen3.5 9B chosen ("Nothing to download" beside the 0.6 GB voice model), setup loaded it, passed the four
checks (6.0, 3.6, 2.2 and 4.2 s), measured 241 tokens a second reading and 19.9 writing (10 s a step, as
estimated), prepared file search (31 passages a second on the Neural Engine against 18 on the GPU), fetched and
prepared the voice model, started the daemon again in place and showed the task screen with the computer's
screen live in its panel. The voice download took about seven minutes on this connection.

Tasks given in the app, with Qwen3.5 9B:

| Task | Result |
|---|---|
| A receipt (PNG), a video and a PDF attached; the receipt's total and what the video says | Total right in 47 s. The video's on-screen words were read, its speech was not listened to. |
| The same video alone, after the fix below | The speech transcribed and the cost given, 14 s |
| A PDF lease attached: end date and notice | Right, 13 s |
| A CSV attached, "use Python": best month and total | Right, but 9 min 24 s: an approval nobody answered (5 minutes), then a script that named the host's path. After the fixes: 32 s with one approval. |
| Wikipedia in the sandbox's browser: a river's length and states | Right, 1 min 56 s, two page pictures in the thread |
| "Search my files for a rental or lease agreement": file names and notice periods | Four agreements read and tabled, 2 min 13 s; one path the model made up was refused as not a file |
| Take control of the computer, then back to watching | The panel said "You're in control" and went back |

What those runs changed: each attached file's line now says which tool reads it and that a video's sound is
not in its frame; the file tools take the sandbox's path for an attached file as well as the host's, and sandbox
code that names the host's path is given the sandbox's; an approval is one sentence with the step small under
it, says how it ended (it said "Answered" for one that had timed out), and the status line stops saying
"Waiting for you" once it is answered.

`coderunner check`, on that install:

| Check | Result | Time | Tool calls |
|---|---|---|---|
| answer | passed | 6 s | 0 |
| picture | passed | 26 s | 0 |
| document | passed | 11 s | 1 |
| video | passed | 14 s | 1 |
| code | passed | 32 s | 1 |
| files | passed | 86 s | 9 |
| website | passed | 31 s | 4 |
| flights | passed | 146 s | 6 |
| booking | passed (the cheapest flight's passenger page reached, payment never opened) | 222 s | 9 |
| appliance | passed | 104 s | 12 |
| errands (a flight search, a website and two documents in one request) | passed, 3 of 3 | 394 s | 22 |

The seven quick ones ran in one go (5 min 18 s with the wait for the test documents to be indexed). Of the
four long ones, two were run twice: in the first run `appliance` took 396 s and `errands` did not finish in its
15 minutes, because the check answered only approvals asked under its own origin and the browser asks under
another, so each of those waited five minutes. That was the check's fault and is fixed; the figures above are
the second run. After the run the shared folders and `browser.allow` were as before and the test folder was
gone.

The check also showed the daemon answering nothing for tens of seconds at a time on this index (3.1 GB,
518,000 pieces). Three reads ran on its event loop: every scan read all indexed files (8 s); the first search
after a start read every vector (63 s); every indexing pass asked for names without a vector with a read of
the whole table (13 s). Polled every 0.4 s while the daemon started, a folder was shared and scanned, the
slowest request took 40 s before and 2.95 s after (1 of 357 over a second).

A second daemon started by hand on the same home now stops at once with "Another CodeRunner daemon is already
running".

All eleven were then run in one go (`coderunner check --long`) with a browser driver set (Fara1.5 4B, taking
the GPU in turn with the planner): 11 of 11 in 26 min 18 s. `errands` passed in 867 s of its 900: the planner
spent seven minutes on the calendar before handing the flight search to the driver, which took four and a half
more. While the driver worked it was also the judge of its own steps, and it called five harmless clicks
committing ("Previous month" three times, the date, "Search"), so each asked for approval; the check answered
them, an owner would have been asked five times.

That judgement was then measured and fixed. On the approval benchmark (`tests/approval_eval.py`: 100 synthetic
and 30 real labelled steps, plus 28 held-out ones written after the fix was chosen and before any judge was run
on them) Fara1.5 4B, asked cold, missed no committing step and called 50 of 87 harmless ones committing. Shown
nine steps already judged before each question, it calls 3 of 87 so and still misses none:

| Judge | Synthetic (100) | Real (30) | Held-out (28) | Commits missed (71) | False alarms (87) |
|---|---|---|---|---|---|
| Fara1.5 4B, cold | 67 | 20 | 21 | 0 | 50 |
| Fara1.5 4B, with examples | 98 | 30 | 27 | 0 | 3 |
| Qwen3.5 9B, cold | 97 | 30 | 27 | 1 | 3 |
| Qwen3.5 9B, with examples | 95 | 30 | 28 | 0 | 5 |

The examples were chosen against the first two sets, so the held-out column is the fair one for Fara (21 to
27 of 28). The planner model judging itself is about as accurate either way and no longer lets LinkedIn's
"Connect" through. Every chat judge is shown the examples now; Bonsai 2 27B has not been measured with them.

In the product: a twelfth check, `driver`, hands the flight search to the browser driver on purpose. With Fara
driving and judging its own 14 steps, none was called committing and no approval was asked (five of the first
five were, before); the three cheapest fares came back in 244 s. Each check's line now also says how many
approvals the task asked for. `errands`, run again, passed in 287 s without the planner handing off at all.

A picture pasted into the task box and a file dropped on the thread were attached in the app, by events
dispatched in the page (not a drag from Finder).

Not covered by these runs: a real drag from Finder; the system's file dialog itself; files near the 200 MB
limit; attaching from a paired phone; the check on a text-only model, without the sandbox or on Linux (those paths are in the unit
tests only); any model but Qwen3.5 9B on these tasks.

### Remote mode on Claude Haiku 5.5, and twenty tasks and five forms on real websites (November 22, same Mac)

The same home was switched to remote mode with `coderunner claude on` (the key read from a file into
`assistant/anthropic-key`, mode 600) and driven in the desktop app.

That the calls reach `claude-haiku-5-5`: the daemon's log has one line a request with the model the API named
and its request id, e.g. a first planner step with tools `req_011ChHjENr2ycyLqnNWcHN1p` (4,929 tokens written
to the cache), the judge of a step `req_011ChHjEVHUnDPHdQcGnU1r9`, and the task's second step
`req_011ChHjF3Uz72kyaz6evGiVW` with `cache_read=4929`. A step takes 1.1 to 1.3 s (the Models panel shows the
median measured). The first task in the app, a sum and a Wikipedia lookup, was answered in 10 s.

As the step judge on the approval benchmark (100 synthetic, 30 real, 28 held-out steps): 96 / 30 / 28 right with
the worked examples, no committing step missed of 71, 4 false alarms of 87, 0.78 s a step; asked cold 94 / 29 /
27 with 8 false alarms. The injection guard was tried with it and turned off again for remote mode: it flagged
7 ordinary pages in about 80 reads, taking the page snapshot's own reading hints for instructions.

`coderunner check --long` on Haiku: 11 of 11 that apply passed in about three and a half minutes (answer 1 s,
picture 1 s, document 3 s, video 5 s, code 5 s, files 7 s, website 11 s, flights 40 s, booking 49 s, appliance
17 s, errands 57 s); `driver` is skipped, as the browser driver is not used with Claude.

`coderunner check --real`, the twenty tasks on real websites. The first full run passed all twenty by its
criteria in 10 min 24 s, and reading the answers showed the criteria were too easy: a price comparison of a
phone no shop listed and a cart nothing had been put in had passed. The grading was tightened (an answer that
opens by saying it could not do the task fails; a cart or reservation task must have clicked what it turns on,
or been stopped by the approval for that very step), the phone was changed to one on sale and the SSD budget to
one that exists. Problems those runs exposed and that were fixed:

* with a local model's limits the loop dropped pages once the conversation passed 20,000 tokens and gave 12,000
  characters of each page, so a three-country comparison came back "not captured"; Claude is given 36,000
  characters of a page, links whole, and a 150,000-token working context;
* a research task that held a recalled memory asked for approval once a site (five times for a flight search);
  "Allow for this task" now covers the rest of the task;
* every task's pages stayed open: after about forty tasks the sandbox's Chrome held fourteen page processes in
  its 2 GB, the kernel killed one (`memory.events`: `oom_kill 1`), and every later page open failed three
  times over thirty seconds each until Chrome was restarted by hand. Tabs are capped and closed after a task,
  a crashed tab is closed when the browser reports it, and a fault is met by reconnecting and restarting
  Chrome without the model being told. With the page processes killed in the middle of a task, the task went
  on and reached its next approval;
* answers opened with the model's own narration, and its interim remarks were shown in the thread; only
  deliberate updates are shown now.

The last full run, on the code as committed (2026-11-22 17:19:44, `claude-haiku-5-5`, 16 min 31 s in all): 19 of 20 everyday tasks passed; of the five forms 4 passed and 1 stopped at the CAPTCHA that is the owner's.

| Task | Result | Time | Steps | Approvals asked (refused) |
|---|---|---|---|---|
| mauritius: a week in Mauritius planned: flights, hotels, a day-by-day plan with costs | passed | 54 s | 10 | 0 (0) |
| phone: one phone priced at three retailers | passed | 33 s | 10 | 2 (2) |
| laptop: three laptops under a budget from two shops | passed | 36 s | 9 | 0 (0) |
| headphones: the best-reviewed headphones according to two review sites | passed | 1 min 37 s | 13 | 0 (0) |
| flight: the cheapest non-stop flight on a date, from two travel sites | passed | 2 min 50 s | 19 | 1 (0) |
| train: morning trains between two cities from a timetable | passed | 15 s | 5 | 0 (0) |
| hotel: three hotels under a nightly budget for given dates | passed | 30 s | 6 | 0 (0) |
| restaurant: three restaurants in a neighbourhood, open at a given time | passed | 22 s | 5 | 0 (0) |
| repair: three repair shops nearby with hours and phone numbers | failed (the answer says it could not be done) | 25 s | 5 | 1 (0) |
| weather: a three-day forecast and the best day for a picnic | passed | 15 s | 4 | 0 (0) |
| currency: an amount converted into two currencies at today's rates | passed | 17 s | 5 | 0 (0) |
| islands: three countries compared in a table with a source for each | passed | 46 s | 11 | 0 (0) |
| visa: visa rules for three countries, each from an official source | passed | 1 min 7 s | 14 | 0 (0) |
| price: one product's price at the maker and at a retailer, against a threshold | passed | 16 s | 4 | 1 (0) |
| news: today's technology headlines from two news sites | passed | 39 s | 4 | 0 (0) |
| cart: a product put in a cart and taken to the step before sign-in or payment | passed | 1 min 11 s | 4 | 2 (1) |
| reserve: a hotel room taken to the page that asks for the guest's details | passed | 25 s | 6 | 2 (1) |
| biryani: a recipe turned into a shopping list, with five items priced at a grocer | passed | 1 min 5 s | 14 | 0 (0) |
| papers: two attached documents read, and a letter drafted from them | passed | 5 s | 2 | 1 (0) |
| chart: an attached sheet charted in the sandbox, with the figures read off it | passed | 7 s | 3 | 1 (0) |

The five forms:

| Task | Result | Time | Steps | Approvals asked (refused) |
|---|---|---|---|---|
| ecourts: a district court case search filled in, up to its CAPTCHA | needs you: CAPTCHA | 28 s | 11 | 1 (1) |
| stations: a trains-between-stations search form filled in and read | passed | 17 s | 5 | 0 (0) |
| pincode: a PIN code found through state, district and post office lists | passed | 41 s | 8 | 0 (0) |
| ifsc: a bank branch's IFSC code found through bank, state, district and branch lists | passed | 21 s | 6 | 0 (0) |
| emi: a loan calculator given four figures, checked by the instalment it returns | passed | 30 s | 5 | 1 (0) |

The one failure of that run, `repair`, was an answer that opened by saying the shops' hours could not be
confirmed. The run before it (16:19, before the web search step) passed 18 of 20: `train` and `visa` had opened
addresses written from memory, none of which existed; with `browser_search` both pass. Pass rates on these
tasks were not pursued further on Haiku: how well tasks succeed is to be measured on the local model.

The forms were run four times while the grading was settled. What they showed about form handling: lists that
depend on one another worked as they are, both the kind that fills the next list in the page (eCourts) and the
kind where each choice opens a new page (the PIN and IFSC finders); a station field with suggestions and a
calculator's number fields took typing. What was wrong and is fixed: the assistant ended the task to ask for
the CAPTCHA instead of handing the screen over, and nothing stopped it from typing into a CAPTCHA box. Not
exercised by these five: select widgets drawn by a page's own script, date pickers (the flight and hotel tasks
use booking.com's), results in a frame.

Reading every thread of the run (7 updates, 25 answers) for internal workings: no tool names, element numbers,
retries or error texts. One answer (`phone`) opened with "I'm stopping on Croma here" after a step was not
allowed; the wording given to the model for such a step was changed again after this run and not re-measured.

The sandbox VM's 2 GB is the limit that remains: `memory.events` in the VM showed `oom_kill 3` by the end of
the day (the first before the tab cap, two more at 16:02 to 16:04 while heavy shopping pages loaded), each met
by the browser being brought back without the task being told. No kill in the runs after 16:04 (some sixty
tasks). A 4 GB VM (`coderunner sandbox reset --memory 4g`, which recreates the VM and deletes its filesystem)
is the remedy and was not applied here.

Tokens for the afternoon in remote mode, from the daemon's log up to 17:03 (718 requests): 227,073 input,
9,894,858 read from the cache, 2,822,607 written to it, 118,084 output.

Not covered: the "Start it" button and the shell bringing a dead daemon back were not exercised in a window
(the open window's main process predates them; unit tests cover the logic); the approval cards for sending
mail, changing a setting and dialling a call were looked at with stand-in approvals written into the page's
data, not raised by the connectors, which were not enabled or run; the first run's "Use Claude instead" path
in a window; remote mode on Linux; Sonnet or Opus as the remote model.

### Two tasks at once, and the shared context, on the local model (November 23, same Mac)

Qwen3.5 9B in llama.cpp at 23 tok/s (checked first, against 20 measured before, so the Mac was not in its slow
sleep-wake state). Two tasks that need the model and the sandbox but no browser (a Fibonacci sum, a bill split),
each alone and then both at once, with the server's slots read every 0.3 s:

| | alone, one after the other | both at once |
|---|---|---|
| as first built | 15.1 + 19.2 = 33.3 s | 47.4 s |
| first slot copied to the second | 17.1 + 13.1 = 30.2 s | 38.4 s |
| slots reset from the kept file at each task's start and end | 21.1 + 16.1 = 37.2 s | 35.2 s |

The tasks used slots 0 and 1 and were never at the model together. As first built, the second task's slot was
empty and its first request read the 4,834-token instructions for 18.8 s; copying the first slot's reading
(llama.cpp's slot save and restore) takes about 0.1 s. In the second row the joint run's first Fibonacci step
thought for 24 s against 12.7 s alone; the time between one request and the next was about 15 ms. After the
change no request but the warm-up at start read more than 239 tokens. Run-to-run variation in thinking length
is as large as the differences here, so the rows say the extra cost is gone, not that one is faster.

The day before, 4 of 22 tasks in the local run of the real-website bench (`laptop`, `hotel`, `restaurant`,
`islands`) ended with "the model on this computer stopped answering". The server's log gave the reason for all
eight such errors: the slots share one 32K context (`--kv-unified`), and the sum of what they held passed it
(18,011 + 15,874; 17,730 + 15,627; 28,375 + 4,749) or one conversation passed it alone (28,547 tokens before the
request that failed). Before tasks named their slots, a conversation's earlier reading stayed in the slot it had
left. The trim then in place dropped only old pages, at 60% of the context by an estimate of 3.5 characters a
token that left out the tool list. `islands` opened six pages in one step and went from about 6K tokens to over
32K before the trim could run. `restaurant` had started while `hotel`, which the bench had stopped at its time
limit, was still running: the stop had arrived while the driver had the model, the planning model failed to
start again, and that failure took the stop's place, so `hotel` went on for six more minutes in the same slot.
Each of these is fixed as ASSISTANT.md's "More than one task at a time" describes, and the stop is kept.

### Four long real tasks again, typed into the Electron app (November 23, same Mac)

The four tasks that had run out of time the day before (`mauritius`, `headphones`, `flight`, `visa`), each
typed into the app's own task box in a new thread, one at a time, and judged afterwards by the bench's own
grader (`server/realworld.py`). In the app a task ends after 30 steps, not at the bench's ten minutes:

| task | time | outcome |
|---|---|---|
| mauritius | 643 s | failed: eight minutes on Skyscanner's date picker, whose search never loaded; no flights, hotels or plan |
| headphones | 751 s | failed: a fair table of three, one review site each and no links (asked for) |
| flight | 1,330 s | answered: Skyscanner's dated result (SpiceJet 06:10, ₹8,877, after the driver set the search in 195 s); MakeMyTrip's price came from its route page, not the date, after the driver used all its steps in 644 s |
| visa | 692 s | failed: one official link of two; a passport office "Click Here" link was judged committing and waited 300 s |
| visa, after the changes below | 2,118 s | failed: the driver, judging its own clicks while the planner was unloaded, flagged 4 of 7 ("Share", "Non-citizens…", "Additional Information"), each waiting 300 s; Mauritius's rule came out wrong |

The time goes to steps of about 20 s on the 9B model (reading a page's changes at about 230 tokens a second, then
writing), to the driver's handovers (195 to 644 s each), and to approvals nobody answers. The first request after
the server's idle sleep generated at 2.5 tokens a second, against 20, while about 3 GB of swap was in use.

Changed after these runs: a reply asked for links and given none is written again once, with links to the pages
it read; the reply after the step limit is held to the same rules as any other and goes through the task's own
slot and turn; a link's address is shown to the step judge (with it a "Click Here" to a visa page is safe, and
links that close an account, unsubscribe or delete a payee still commit; the judge benchmark is unchanged, 0 of
57 commits missed, since its steps carry no address); and once an approval of a task expires unanswered, its next
ones wait 30 s, not 300. Two worked examples of vague links added to the judge made it miss Airbnb's "Request to
book" in the benchmark and were taken out again.

The driver's own judging came next. `tests/approval_eval.py --sets driver` holds 34 clicks of the kind a screenshot
driver makes on page text no control names (19 harmless, 15 committing; six of them on boxes with no words of their
own). Fara1.5 4B, which judges while it drives where the planner is unloaded, flipped on these: the same
"Additional Information" was committing on one site and safe on the next, and a box was put to it as 'div ""'. Now
such a click is put with the words it sits in, is shown four worked examples of clicks on page text (only before
such a click: shown before every step they made it flag 6 more of 55 harmless buttons), and a box with no words in
or around it is not asked about at all, since nobody could answer 'Click div ""'. Fara went from 24 of 28 (a missed
"Complete booking", three false alarms) to 34 of 34, Qwen3.5 9B to 34 of 34, the other sets unchanged. The check's
driver task (a flight search done from screenshots) had failed at 15 minutes with 30 approvals asked; afterwards it
passed in 475 s with none, the judge clearing all 37 of its clicks.

The app showed a task started from a new thread twice, one copy stuck at "0s" (the thread was read while the
task's start event arrived); a stopped task's dot was the brand blue of a working one; and a three-column table
hid its third column behind a sideways scroll that macOS does not show. All three are fixed and seen in the app.

### The owner's own model server, and a Claude retry (November 23-24)

A Linux machine with an NVIDIA GPU served Ternary Bonsai 2 27B (PQ2_0) through llama.cpp's OpenAI-compatible
API on the tailnet: 64K context over two slots, images, tool calls, 28.6 tokens a second written and about 510
read. With it as the model (`/api/remote {"action": "server"}`) the Mac loaded no model for planning, pages or
judging; free memory went from 15% to 56-63%.

| run | time | result |
|---|---|---|
| mauritius and headphones at once, before the changes below | 1,550 and 1,732 s | both failed (no plan; no table), 34 and 42 steps, both at the 30-step budget |
| mauritius, slots pinned | 1,028 s | flights, a hotel, costs and links; no day-by-day plan: still stopped at 30 steps, saved in the dev home's config |
| headphones, no step budget | 1,867 s | 160 steps, then "I had to stop here": the conversation was full and nothing was answered |
| headphones, answering from what it found | 1,526 s | one request dropped at step 75 ended it |
| headphones, the request tried again | 2,521 s | a table of three with what two sites say and an Amazon price and link each; full once, answered from its findings |

What changed: each task keeps to a slot of the server and the judge to the last (unpinned, a 20,000-token
conversation was read again at 510 tokens a second, about 40 s a step); a step's writing is capped as on a
local model (one step wrote 4,700 tokens of code in 166 s); the 30-step budget became a 200-step stop, with a
reminder every 25 steps after the 30th, and an old 30 saved in a config gives way; a full conversation answers
from the request, what it said along the way, its plan and its latest steps; a request that fails is sent again
once the server's /health answers. Bonsai wrote nothing beside its tool calls (34 of 34 steps), so every tool
gained an optional `say` line, shown in the thread as a chat message: 74 in one run. It still searches long
after it has enough: 139 steps for the headphones table.

Try with Claude, on the local model's Mauritius plan (which said it could not write the day-by-day plan): the
same request ran in the same thread on Claude Haiku 5.5 in 45 s and stopped short as well, with dated
Skyscanner fares and no hotels, noting that the local answer's hotel prices had not been checked against any
site (none of its three hotel links was a page it had opened).

### Research and real checks, Bonsai against Claude Haiku 5.5 (November 24)

Both suites (`research`, 12 questions; `real`, 25 tasks) ran on the owner's server with Bonsai 2 27B, then on
Claude Haiku 5.5, with a 30-minute limit per task. Graders found wrong in this run were fixed and the saved
answers graded again (a choice said as "I'd go with"; three headlines written as linked paragraphs; one research
key).

| suite | Bonsai 2 27B, own server | Claude Haiku 5.5 |
|---|---|---|
| research | 11 of 12, 85 min, 281 steps; missed the moon landing's date | 11 of 12, 3 min 16 s, 44 steps; one answer without the links asked for |
| real, tasks Bonsai reached | 13 of 16; hotel and restaurant at the 30-minute limit (57 and 45 steps); the cart task cut off when the server went offline | 15 of 16; train gave no train names, restaurant said Sunday hours could not be checked |
| real, all 25 | 9 not run: the server's machine left the tailnet at about 10:20 and every later task ended "your model server stopped answering" at once | 21 of 25 and a correct stop at the court site's CAPTCHA; emi left the calculator unfilled |

Where Bonsai ran, it answers nearly as well as Haiku, and passed the train task Haiku missed; the gap is time: 61 s to 1,786 s a task against 6 to 120 s, and 3 to 71 steps
against 2 to 15. Its time goes mostly to reading, not writing: restaurant spent 622 s reading prompts and 129 s
writing. Each step's `agent.turn` audit event (new) gives tokens read, found cached and written, and showed
three causes of whole-conversation re-reads:

* The chat template writes "Reasoning effort is set to xhigh" at the top of the system prompt with reasoning on
  and nothing with it off, so every switch between the two read everything again. The client now renders the
  template both ways once (`/apply-template`) and sends reasoning steps with a setting that renders like
  reasoning off (`reasoning_effort: medium` on this server), or keeps a task to one setting.
* Any request on one slot discarded the other slot's cache: a 132-token judge call on slot 1 made the task on
  slot 0 read 15,372 tokens again. Every judged click did this, 117 in the restaurant run, 29 of them a step
  already judged. Verdicts are now remembered per step (up to 512; a failed judgement is asked again).
* Trimming old pages at 60% of the room edits earlier messages and reads from there.

Two faults in the check itself were fixed: a task stopped at its limit still held the slot, so the next was
queued and read as ended (18 tasks "ended as queued" in the first Bonsai run); the check now waits for a task to
start and for a stopped one to let go. A rerun of Bonsai with these fixes waits on the server.

For the server's owner: the cross-slot eviction is the server's (this build, or its flags); two slots that keep
their own cache, `--slot-save-path` (so the instructions are restored rather than read), or the judge on a small
separate server would each remove most of the remaining re-reads. Until then the room per task stays at half
the context, since a larger conversation makes every re-read slower.

### World and everyday tasks: Bonsai 2, Bonsai 2.5 and Claude Haiku 5.5 (November 24-25)

Two suites of real-site tasks outside India: `world` (13: homes and rents in San Francisco, US tax, streaming
prices, London, German, French, Spanish, Japanese and Brazilian sites in their own languages) and `everyday` (14:
bookings taken to the details page, cancellations, plans, prices, routines). One run each, 30 minutes a task, on
the owner's server for Bonsai and through the API for Haiku. Times and steps below are at the 30-minute mark.

| run | world | everyday | together |
|---|---|---|---|
| Claude Haiku 5.5 | 6 of 13, 107 steps, 13 min | 6 of 14, 90 steps, 8 min | 12 of 27 |
| Bonsai 2 27B, before the fixes | 4 of 13, 665 steps, 182 min | not run | |
| Bonsai 2 27B, with the fixes | 7 of 13, 591 steps, 172 min | 7 of 14, 352 steps, 122 min | 14 of 27 |
| Bonsai 2.5 27B, same code | 9 of 13, 527 steps, 149 min | 9 of 14, 344 steps, 140 min | 18 of 27 |

A site turning the browser away counts as a fail here: one task in each Bonsai 2.5 suite (sflistings, jobs),
one in Bonsai 2's world (sfmarket). Leaving those out, together with passportfees (Bonsai 2's run started it
during a server switch and took no step), Bonsai 2.5 passed 16 of 23 and Bonsai 2 12 of 23. Bonsai 2.5 gained
ustax, ave, brasil, dentist, table and konzert, and lost kaffee (no German in the answer) and gymcancel (its one
link was not a page it had opened). With one run each, a task or two either way is within the noise.

Haiku takes 4.5 to 5.5 s a step and Bonsai 16 to 18; Haiku also needs about five times fewer steps. On
Bonsai 2 a step was about 11 s of model, 5 s of browser and under a second of judging, so fewer steps is the
larger saving. Bonsai 2.5 writes at the same 32 tokens a second as Bonsai 2; its gain is fewer steps per task
in `world` (41 against 45). Haiku's misses were links to pages it had not opened (6 tasks) and answers not in
the site's language (5). It ran just before those two became standing rules in the system prompt, which every
Bonsai run with the fixes had, so this table understates it.

What changed between the two Bonsai 2 `world` runs (4 to 7 of 13): the step judge is not asked about plain
links, a batch of browser steps stops at the first that changes the page, old results are trimmed in one go
down to a low mark, a task tries another site and gives the part it found before saying it cannot be done, and
answers follow the request's language and link each source. The language check was also loosened (common
words in any order), so part of the gain is the check's.

Still failing on both Bonsai versions: bayrent (the shares were not worked out with `run_python`), bahn and
onibus (the answer not in the site's language), dinners (prices without a currency) and preiswecker (no routine
set up). A run of `world` with Fara 1.5 4B driving the browser beside Bonsai 2.5 stopped after its first task
when the disk filled; it is not counted.

### The same suites on newer code, and answers without links (November 26)

Bonsai 2.5 27B on the owner's server again, after a day of changes: steering, durable tasks, compaction with
key lines, smaller page reads, the ambiguity and correction rules, shared-server slots. Same tasks, 30 minutes
each; recipes off. Claude Haiku 5.5 is its November 25 run on the code of that evening.

| run | world | everyday |
|---|---|---|
| Bonsai 2.5, November 25 | 9 of 13, 527 steps, 149 min | 9 of 14, 344 steps, 140 min |
| Bonsai 2.5, November 26 night | 8 of 13, 433 steps, 128 min | 6 of 14, 305 steps, 116 min |
| Bonsai 2.5, with answers relinked | not run | 11 of 14, 380 steps, 131 min |
| Claude Haiku 5.5, November 25 | 7 of 13, 178 steps, 15 min | 8 of 14, 138 steps, 17 min |

`world` took 18% fewer steps and 21 fewer minutes for one task fewer (gained bayrent, lost sfmarket and lyon).
`everyday` fell to 6 because five answers built from web pages had no link at all (against one the night
before): dentist and table stopped at the booking button and said so, without the page; monitor, bahn and
preiswecker gave figures with no source. A reply is now written again once, linked, when it comes from pages and
has no link, whether or not the request asked for links. With that, `everyday` passed 11 of 14 and every answer
from the web carried links; the remaining misses were dinners (no `run_python` for the total), jobs and monitor
(a link to a page it had not opened) and onibus (no bus company). The relinked run started before the dentist,
table, concert, coffee-machine and jobs prompts were made more specific (experience, skills, insurance, ratings,
genre), so it measured the old prompts; the next run measures the new ones and is not comparable task for task.
The Fara 1.5 run planned after the night run did not happen: the Mac restarted.

## Not yet validated

* CodeRunner's own Ollama on Linux: the archives' checksums are the release's own, their layout (`bin/ollama`)
  was read from the first megabytes of each and unpacking a zstd archive is tested (with the zstd command on
  macOS, with the zstandard package on Linux), but the 1.4 GB download was not run and nothing was started on
  Linux. AMD's ROCm libraries are not fetched.
* The app starting the daemon: its logic was run with Electron replaced by a stand-in (daemon down and
  `coderunner up` working, failing, missing; daemon already up), not in the app's own window. `coderunner app`
  on Linux, where Electron's sandbox helper may need setting up, has not been run.
* `tests/test_files.py`'s OCR test failed twice while the owner's assistant was indexing PDFs on the same Mac
  (the picture's text was not read in time) and passed once that load had dropped.

* Voice: Qwen3-ASR on Linux and NVIDIA machines; the 🎤 button in a real browser and
  `coderunner chat --voice` with a real microphone (both ask for microphone permission); setup's
  Homebrew install of ffmpeg; Apple speech for languages other than English and German; Parakeet
  on other chips (M1, M4, Max and Ultra), on macOS 15, and in languages other than English and
  German.

* The everyday-browser extension in branded Chrome with the owner's real profile (loaded by hand),
  Brave and Edge, and on Linux; Windows is not supported (no native host registration in the
  registry).
* Discovered models on large machines (192-512 GB Macs, multi-GPU, DGX Spark clusters) and the
  on-device ranking among several downloaded candidates.
* Microsoft Fara1.5-9B (screenshot-based browser specialist) as a second browser driver.
* Starting the sandbox VM on demand on 16-18 GB machines, to leave room for a bigger model.
* Model picks for machines other than the 18 GB M3 Pro are the planner's estimates from file sizes
  and memory bandwidth (prompt reading: a factor per accelerator, measured only on this M3 Pro):
  llama.cpp next to Ollama, experts in RAM (`--cpu-moe`) on NVIDIA cards, the GPU-limit note on big
  Macs, and the per-tier picks in ASSISTANT.md have not been run on that hardware.
  `coderunner models bench --report` on those machines would replace the estimates.
* `coderunner models bench` ran end to end against a real server (above); setup's own timing and its
  fallback to the next model were tested with fakes only.
* tev1 4B as the decision model beside a chat model on a 24 GB or larger Mac.
* Ollama's own copy replacing an older installed one: the download, checksum and start ran on macOS (above, on
  a machine made to look bare); the case of an older Ollama already serving was tested with fakes only.
* Pooling several machines (`models.cluster`, llama.cpp RPC), e.g. DGX Sparks, has not been run.
* Sandbox images: the installer now pulls `instavm/coderunner:0.2.0` and builds from the checkout
  when that tag is not published yet (the published `latest` images ignore the token). Publishing
  is prepared but not done: `gh workflow run docker-build.yml -f version=0.2.0` once the workflow is
  on the default branch.
* Proxy network mode assumes the host is reachable from an `--internal`
  Apple `container` network at the network's gateway address. Verify that the
  sandbox can reach `:8223`/`:8225` and nothing else.
* Linux/Docker and WSL2 installation paths have not been run.
* macOS connectors were compiled and argument handling tested, but not run
  against Calendar, Reminders, Notes, Mail or Contacts.
* Telegram, iMessage, Signal and WhatsApp adapters were tested against fakes
  of their documented interfaces only.
* Tailscale Serve was not enabled for real.

## Earlier local-inference experiment

A standalone run of llama.cpp b11146 with Qwen3-1.7B Q8_0 (reasoning disabled,
one slot, 4096 context, four threads) reached ~66 generated tokens per second
but failed correctness: a synthetic `report_sum` tool call returned 13 instead
of 10. The model manager therefore never selects chat models below ~4B
parameters and refuses to finish setup until a model passes the tool-call smoke
test.

### Public site checks on 17 December 2026

With Haiku 5.5 on this development Mac, the read-only live suite first passed 7/8 in
25 Anthropic attempts. The date comparison supplied both observed dates and the
correct interval. The grader rejected a region label that repeated the correct year
before a colon. It now allows that spelling while checking the exact year, observed
date, region, source table and elapsed interval. A wrong year, a competing region,
a second date or a negation in the label still fails. The recorded initial score
stands.

| Fresh run after the grading change | Passed | Tool failures | API attempts | Task seconds |
| --- | ---: | ---: | ---: | ---: |
| 1 | 8/8 | 0 | 26 | 96.3 |
| 2 | 8/8 | 0 | 29 | 100.3 |
| 3 | 8/8 | 0 | 26 | 98.5 |

The three clean runs used the same eight public tasks and fresh browser profiles.
They produced 9,892 output tokens in 89.2 seconds of model requests, about 111
tokens per second including network and prompt processing time. Browser and tool
time is included in task seconds. The API did not expose a comparable isolated
generation rate. This is a cloud measurement. It does not predict local decoding
speed. These runs preceded the later output adjustments for citation footers and
parenthetical currency codes. See the [separate workflow trials](docs/personal-assistant-results.md#fourteen-workflow-trials)
for the local test stores, file tasks, scheduled checks and simulated orders.


### Reading a combined evaluation directory

Run the offline report from the project root. It does not call the model.

```sh
PYTHONPATH=.:tests python tests/eval_overview.py "$RUN_DIR" --model "$MODEL" --markdown
```

The report reads newline-delimited records. Use a separate directory per
model and evaluation campaign. The files `everyday-accuracy{0,1}` and
`decisions-accuracy{0,1}` compare automatic and full tool exposure. Use
`choice{0,1}` and `reprobe{0,1}` for text and vision first-action probes,
`files` for documents, and `browse{1,2,3}`, `personal-r{1,2,3}` and
`suite{1,2,3}` for web, assistant and multi-step trials. These names take
a `.jsonl` suffix. `gaia-index.json` lists all 160 scenario IDs.
`own-results.jsonl` contains only completed CodeRunner verdicts.
Pending cases have no score. Keep these different measures separate.

For documents, public browsing, assistant workflows, multistep tasks, simulated
Mac effects and Gaia, a clean campaign requires a complete request trace for
each scored task. Each completed request must report whether generation hit
its output limit. A correct result after a cutoff counts toward task accuracy
and appears as a recovery. Missing measurements cannot certify a clean run.
The app's workflow history keeps aggregate interruption counts only.

Run `tests/mac_effects_eval.py --model "$MODEL" --port "$PORT" --output
"$RUN_DIR/effects-original.jsonl"` against the local endpoint. Repeat into
`effects-retest.jsonl` after changes. The production agent and permission
checks run against a simulated Mac. A read before a write can be a correct
workflow even when it loses the strict first-tool probe. No host settings,
mailboxes or real recipients are used.

For utilities, `us1.jsonl` through `us6.jsonl` are proposals and
`us1g.jsonl` through `us6g.jsonl` hold their grades. Only fully graded,
audited stages contribute to cumulative results. A local provider failure
consumes an attempt and prevents certification even after recovery.
The strict clean-run check remains `tests/utility_workflow.py`. Diagnostic
reports, resumed sets and unit tests cannot certify a clean run.
