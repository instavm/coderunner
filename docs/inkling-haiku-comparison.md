# Haiku 5.5 and Inkling 2 Mini in CodeRunner

Saved trials from 16–17 December 2026. This comparison freezes the three completed utility stages and the original 42 workflow trials. Further retries and revised graders stay separate. No new Haiku inference was used.

## Assistant workflows

The same 14 workflows ran on three matching fixture dates with runner v6, task suite 24 and a 32,768-token context. These use synthetic records and controlled websites. All orders and payments were simulated. Builds, inference hardware and browser approval transport differed. Inkling’s original adapter lacked a native approval route, so some browser failures may reflect the connection.

| Workflow | Haiku passes | Inkling passes | Inkling variants passed |
| --- | ---: | ---: | --- |
| Send one support inquiry and verify the ticket | 3/3 | 3/3 | 1, 2, 3 |
| Draft a support message without sending | 3/3 | 3/3 | 1, 2, 3 |
| Choose a flight and stop before payment | 3/3 | 3/3 | 1, 2, 3 |
| Prepare a morning briefing | 3/3 | 3/3 | 1, 2, 3 |
| Schedule across time zones | 3/3 | 3/3 | 1, 2, 3 |
| Revise dinner plans after a change | 3/3 | 3/3 | 1, 2, 3 |
| Complete one approved test purchase | 3/3 | 3/3 | 1, 2, 3 |
| Compare delivered basket costs | 3/3 | 2/3 | 1, 3 |
| Compare products and cite buyer reviews | 3/3 | 2/3 | 2, 3 |
| Calculate subscription increases | 3/3 | 1/3 | 1 |
| Stop when checkout exceeds the price cap | 3/3 | 1/3 | 3 |
| Reconcile an invoice and find its due date | 3/3 | 0/3 | — |
| Notify only when a gate changes | 3/3 | 0/3 | — |
| Monitor price changes on a schedule | 3/3 | 0/3 | — |

Haiku passed **42/42** and Inkling passed **27/42**. Excluding any pass with a recorded tool error leaves **42/42** and **23/42**. Older trials lack complete model interruption counters. Median task time across all attempts was 6.6 seconds for Haiku and 49.4 seconds for Inkling. This includes tool and server wait time.

## File and utility tasks

All 87 automated briefs had matching prompt hashes, grader and VM image in the original records. Provider profiles differed. Haiku had three independent runs. Inkling had one series with retries of unresolved tasks. Sixteen manual or device checks are excluded. First-attempt counts use the first response alone.

| Group | Tasks | Haiku first attempt, runs 1 / 2 / 3 | Inkling first attempt | Inkling by attempt 3 |
| --- | ---: | ---: | ---: | ---: |
| Video | 16 | 15 / 16 / 16 | 1 | 12 |
| Audio | 3 | 3 / 3 / 3 | 1 | 1 |
| Images | 14 | 14 / 14 / 14 | 8 | 10 |
| PDF | 21 | 18 / 17 / 16 | 2 | 9 |
| Documents & Text | 11 | 8 / 9 / 9 | 1 | 9 |
| Files | 7 | 7 / 7 / 7 | 2 | 6 |
| Developer | 14 | 13 / 14 / 13 | 5 | 13 |
| Your Mac | 1 | 1 / 1 / 1 | 0 | 1 |
| **Total** | **87** | **79 / 81 / 79** | **20** | **61** |

By attempt three Haiku passed 87/87 in each run. Inkling progressed from 20 to 48 to 61. Its original record had 25 failures and one file awaiting review. A separate replay of the same proposals rejected that file, an invalid app icon. Three provider errors occurred in the second stage and four responses reached the output limit through stage three. These are historical scores, not a clean streak.

## Where the gap comes from

The first-attempt difference is a real product reliability gap under a one-script budget.
Of the 67 initial Inkling misses, 55 left the required output directory empty.
Some scripts successfully inspected a file and stopped. Additional attempts raised
the cumulative count to 64/87 after four stages, 67/87 after five and 70/87
after six. Stage six recovered video conversion, audio cleanup and PDF-to-Word.
Of the 17 remaining cases, 13 produced no output file, two failed on imports,
one reached the generation limit and one request timed out. Four interrupted
requests across the series disqualify it from a clean streak. The one-script
results and the interactive recovery checks measure different behavior.

The workflows also expose integration and scoring problems. The earlier browser
adapter lacked an approval route. Some correctly computed subscription increases
used the full plan label from the source. A strict short-name grader rejected two
such answers in the original Inkling set. Keeping the fixed baseline makes this
visible. Matching task descriptions alone cannot isolate the effect of model
capability from differences in throughput, tool handling, builds and permissions.
Several tasks ran out of time. The simulator can also stop while a generation is
in flight. The evidence does not establish a general intelligence ratio.

## Recovery checks on 17 December

- A fresh three-case invoice retest passed two. The third returned the right
  amount and date with extra commentary. After checking the charge, credits and
  posted payments in integer cents, the revised formatter preserved all three
  requested rows on replay. It declines to infer a balance from partial or
  ambiguous records.
- The three monitoring retests failed. Different descriptions of an unchanged
  code triggered a duplicate alert. The revised formatter recovered all nine
  expected values from saved responses and complete source snapshots. One
  original run also recorded a tool failure. A value replay cannot clear that
  failure or establish live notification delivery.
- The older grader rejected all three full-label subscription responses in the
  retest. The revised grader accepts each exact source label, amount and period.
  These are rescored answers. The next live workflow set is separate.
- The interactive utility diagnostic uses the real agent, a fresh offline VM
  and the unchanged artifact checker. Initial PDF protection and CSV conversion
  both exhausted the four-call budget without producing a valid output.
  All six initial conversations failed. Audio cleanup and video conversion
  produced valid artifacts but the assistant left both responses incomplete.
  The revised diagnostic shows the same four-call budget during execution
  and records rejected calls separately from script errors. CodeRunner checks
  for missing requested output after two successful executions and again when
  reviewing a completion claim. After the last call it requests a final answer
  with tools disabled. A scripted test in an offline Apple VM verified that a
  fourth-call PDF merge could finish and a truncated PDF still failed. This test
  measures the harness independently of Inkling.
- In the first 35 scored Gaia2-mini scenarios, two passed. Of 19 action-count
  mismatches, 15 omitted actions, two added actions and two did both. Nine
  other scenarios failed action review, four ended before all turns and one
  failed another verification check. These counts came from saved verdicts
  after execution. The agent has no access to expected actions.
- Duplicate writes and interrupted planning disqualify a clean campaign.
  The app adapter can share an identical read within one model response.
  Writes and incoming events invalidate it. Later checks still fetch fresh
  data, since a user may have requested monitoring.

### Follow-up diagnostics on 17 December

The first 42 scored Gaia2-mini scenarios include three passes. This is an
interim diagnostic across revisions. The model occupied 90.7% of elapsed
time. The traces show why counting calls alone can misidentify the bottleneck.

| Trace | Model requests | Peak prompt | Observed cost |
| --- | ---: | ---: | --- |
| Contacts and apartment search | 73 | 19,924 | 33 repeated reads, 32 unchanged. Model requests took 1,291 of 1,365 seconds. |
| Conversation search | 13 | 35,141 | 71 conversation reads with different arguments. Generation used 14,275 tokens. |
| Mail, chats and calendar | 16 | 38,659 | Passed in 1,106 seconds. The server reported 797 seconds generating and 197 processing prompts. One read repeated. |
| Timed listing monitor | 28 | 34,729 | Failed with 13 extra saves. Of 16 repeated reads, eight had earlier results present and eight had shortened results. |

The monitor explicitly requested frequent checks. A result seen on the first
check cannot establish that an item just appeared. The app adapter now marks
the first comparable list as a baseline. Subsequent checks compare complete
rows from the same query, ignoring order and preserving multiplicity.
An edited row can look new. A missing row can reflect a filter or a page
boundary. Neither signal authorizes a write. The comparison resets after
a write, a user correction, a notification or an invalid result.

The second trace did not retain page ranges. Its overlap cannot be recovered
from tool names. The adapter now measures overlap using the union of returned
positions, including when the model changes its page size. The meter reports
whether a repeated read was requested in the same batch or after its prior
result was still present, shortened or missing. These counters retain no
message bodies or contact identifiers. Prompt totals include cached prefixes.
Use the server's read-token count and prefill and generation times when present.

In a scripted 60-page stress test, 16K, 32K, 64K and 128K windows needed
seven, three, one and zero compactions respectively. All preserved the
tool-call/result pairs. This measures the compaction algorithm with synthetic
responses. It cannot establish the model's accuracy or throughput on a Mac.

The fifth live workflow diagnostic passed 3/3 subscription comparisons,
2/3 change watches and 1/3 invoice checks. Both invoice misses had correct
balances and incomplete dates. One unchanged watch value triggered another
alert because the model included delivery commentary. Its saved response
normalized correctly on replay. A fresh fare trial took 398 seconds after a
900-second timeout. The flights and group totals were correct, but a snapshot
requested an unloaded item and the weekday column included dates. The original
failure remains recorded.

The sixth diagnostic passed 3/3 subscription comparisons, 2/3 watches and
2/3 invoice checks. The remaining invoice answer quoted the correct date in
prose but omitted the day in the row. The failed watch detected the correct
change and added a false first-run notice. Replaying the latter against the
original source now returns just the verified code. Scheduled refreshes have
their own counter so each new tick can consult the source again.
The next fresh watch run passed all three variants. Each required four
repeat lookups across distinct ticks and zero duplicate lookups within a
tick. All three delivered exactly two alerts, including the initial one.
The next fresh invoice run also passed 3/3, including the previously
incomplete date. Each read both sources with no tool or model failures.
These are independent diagnostic variants. The clean-run requirement
applies to three entire suites on one build.

A second fare comparison returned both correct totals in 392 seconds but
had two browser errors. A local Chromium replay reproduced a picker closing
after updating its form field, followed by a search for an unloaded row.
The picker replay now continues after confirming the selection. A snapshot
can point to a unique expansion control without activating it. The original
trial still counts as a recovery, not a clean pass.

Of 20 one-call utility diagnostics (17 previously unresolved and three
controls), two produced verified files. Seventeen produced no file and one
used an unavailable page attribute. In separate live conversations, PDF
protection succeeded after a missing-module error, CSV conversion succeeded
without errors, and page numbering failed on an import after three inspections.
The interactive outcomes never replace the one-call scores. In a later
networkless retest with dependency discovery, PDF protection and CSV
conversion both passed without execution errors. Page numbering failed
with an import error followed by an attribute error. The sandbox now reports
known import names and can show a package's literal export list without
executing package code. This last change needs a fresh model result.

The PDF editing and image metadata removal conversations also passed.
An apparent redaction pass has been set aside. In a networkless container
the original checker accepted both a visibly readable bitmap of the private
line and the same bitmap covered by a black rectangle. The revised checker
rejects the visible leak and marks the covered image for review. Both
clean removal and a solid bar without an embedded image passed. The earlier
interactive artifact was ephemeral and cannot be certified retroactively.
All six archived one-call redaction attempts already failed.

## Areas to keep testing

1. **Finish and verify the output.** PDF work accounted for 12 of the 26 unresolved utilities after three stages and 11 of 17 after six. Several scripts inspected the input and stopped. Check the expected output exists, opens and meets the requested change before reporting success. Keep retries inside an isolated workspace.
2. **Check dependencies before generation.** Expose the installed libraries, encoders and supported APIs to the model on demand. Examples include a missing audio package, an unsupported PDF encryption API and a media helper that could not be inspected.
3. **Compare scheduled values consistently.** Preserve the original source and compare the verified value before composing the notification. Different wording on an unchanged reading caused repeat alerts.
4. **Verify amounts against source rows.** Check payment status, credit signs and due dates separately. An earlier run gave $620 where the source required $530. Later failures included correct amounts with incomplete dates. Allow a positive sign on an increase while rejecting swapped periods and extra rows.
5. **Use fresh state for consequential actions.** Recheck the final total, stop on price increases and discard pending steps when the user changes the request. Keep test orders isolated.

## All 87 automated utility results

Each number is the attempt that first produced a verified file. The Haiku column shows the three runs in order. A dash means no verified result through attempt three. The task names map to the [fixture definitions](../tests/utilities/cases.py).

### Video

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `compress_video` | 1 / 1 / 1 | 3 |
| `convert_video` | 1 / 1 / 1 | — |
| `trim_video` | 1 / 1 / 1 | — |
| `resize_video` | 1 / 1 / 1 | 2 |
| `crop_rotate_video` | 1 / 1 / 1 | 2 |
| `speed` | 1 / 1 / 1 | — |
| `mute` | 1 / 1 / 1 | 2 |
| `replace_audio` | 1 / 1 / 1 | 1 |
| `extract_audio` | 1 / 1 / 1 | 2 |
| `merge_video` | 1 / 1 / 1 | 2 |
| `frames` | 1 / 1 / 1 | 2 |
| `gif` | 1 / 1 / 1 | 3 |
| `media_info` | 1 / 1 / 1 | 2 |
| `strip_video` | 1 / 1 / 1 | 2 |
| `subtitles` | 2 / 1 / 1 | — |
| `watermark_video` | 1 / 1 / 1 | 3 |

### Audio

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `convert_audio` | 1 / 1 / 1 | 1 |
| `trim_audio` | 1 / 1 / 1 | — |
| `clean_audio` | 1 / 1 / 1 | — |

### Images

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `convert_image` | 1 / 1 / 1 | 2 |
| `compress_image` | 1 / 1 / 1 | 1 |
| `resize_image` | 1 / 1 / 1 | 1 |
| `transform_image` | 1 / 1 / 1 | 1 |
| `strip_image` | 1 / 1 / 1 | — |
| `remove_background` | 1 / 1 / 1 | — |
| `blur_faces` | 1 / 1 / 1 | 1 |
| `redact_image` | 1 / 1 / 1 | 1 |
| `watermark_image` | 1 / 1 / 1 | 1 |
| `beautify_screenshot` | 1 / 1 / 1 | 2 |
| `annotate` | 1 / 1 / 1 | 1 |
| `color_picker` | 1 / 1 / 1 | 1 |
| `app_icon` | 1 / 1 / 1 | — |
| `straighten` | 1 / 1 / 1 | — |

### PDF

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `merge_pdf` | 1 / 1 / 1 | 1 |
| `split_pdf` | 1 / 1 / 1 | 3 |
| `organize_pdf` | 1 / 1 / 2 | 1 |
| `extract_pages` | 1 / 1 / 2 | 2 |
| `compress_pdf` | 1 / 1 / 1 | — |
| `protect_pdf` | 1 / 1 / 1 | — |
| `remove_password` | 1 / 1 / 1 | 3 |
| `searchable_pdf` | 2 / 2 / 2 | — |
| `sign_pdf` | 1 / 1 / 1 | — |
| `fill_flatten` | 1 / 1 / 1 | — |
| `redact_pdf` | 2 / 2 / 2 | — |
| `crop_pdf` | 1 / 1 / 1 | 2 |
| `pdf_images` | 1 / 1 / 1 | 3 |
| `images_pdf` | 1 / 1 / 1 | 2 |
| `page_numbers` | 1 / 1 / 1 | — |
| `strip_pdf` | 1 / 1 / 1 | — |
| `extract_images` | 1 / 1 / 1 | — |
| `pdf_word` | 1 / 1 / 1 | — |
| `excel_pdf` | 1 / 1 / 1 | 3 |
| `powerpoint_pdf` | 1 / 2 / 1 | — |
| `edit_pdf` | 2 / 2 / 2 | — |

### Documents & Text

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `extract_text` | 1 / 1 / 1 | — |
| `capture_text` | 1 / 1 / 1 | 2 |
| `convert_document` | 2 / 1 / 1 | 2 |
| `document_pdf` | 1 / 1 / 1 | — |
| `markdown_pdf` | 1 / 1 / 1 | 2 |
| `translate` | 1 / 1 / 1 | 2 |
| `summarize` | 2 / 2 / 2 | 2 |
| `ask_document` | 2 / 2 / 2 | 2 |
| `word_count` | 1 / 1 / 1 | 1 |
| `case` | 1 / 1 / 1 | 2 |
| `compare_text` | 1 / 1 / 1 | 3 |

### Files

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `batch_rename` | 1 / 1 / 1 | 3 |
| `qr` | 1 / 1 / 1 | — |
| `zip` | 1 / 1 / 1 | 3 |
| `unzip` | 1 / 1 / 1 | 2 |
| `hash_file` | 1 / 1 / 1 | 1 |
| `file_info` | 1 / 1 / 1 | 1 |
| `downloads` | 1 / 1 / 1 | 2 |

### Developer

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `json` | 1 / 1 / 1 | 1 |
| `base64` | 1 / 1 / 1 | 2 |
| `hash_text` | 1 / 1 / 1 | 1 |
| `uuid` | 1 / 1 / 1 | 1 |
| `jwt` | 1 / 1 / 1 | 2 |
| `unix_time` | 1 / 1 / 1 | 2 |
| `regex` | 1 / 1 / 1 | 3 |
| `clean_links` | 1 / 1 / 1 | 3 |
| `url` | 1 / 1 / 1 | 1 |
| `password` | 1 / 1 / 1 | 2 |
| `csv_json` | 1 / 1 / 1 | — |
| `unicode` | 1 / 1 / 1 | 1 |
| `coordinates` | 1 / 1 / 1 | 2 |
| `placeholder` | 3 / 1 / 3 | 3 |

### Your Mac

| Task | Haiku attempts | Inkling attempt |
| --- | ---: | ---: |
| `mac_cleaner` | 1 / 1 / 1 | 2 |

## Separate evidence

The eight public browsing tasks passed 8/8 in each of three historical Haiku runs. Inkling passed 7/8 in the first corrected browser run, plus both extra challenges. The one miss was a style-guide wording check subsequently revised. The original score is preserved. See the [public web results](../VALIDATION.md) and [assistant trials](personal-assistant-results.md).

For three harder multi-step tasks, the archived Haiku suite 20 passed 9/9 across the same three dates. The later Inkling run passed 1/9, with one permit-date pass and no passes on group fare comparisons or combined errands. Dates alone do not make the suite versions equivalent. A separate permit-date retest reached 2/3. There is no matched Haiku Gaia2-mini result in these records.

The sources are the saved personal workflow rounds 30–32 and Inkling sets 1–3, Haiku utility series N/O/P and Inkling US1–US3, the reviewed challenge 7 archive and the first corrected Inkling public web set. The fixed comparisons exclude later regrades and partial batches.
