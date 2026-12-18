# Browser performance and voice cancellation

17 December 2026

## What we changed

A voice request could finish after its owner ended Talk or changed chats. Each recording now owns its audio and a cancellation signal. CodeRunner discards obsolete microphone callbacks and responses, including the dictation fallback and requests for remote review. The server checks for disconnection after local transcription, before dispatch. Ending Talk does not undo a task that has already started. Use Stop for running work.

The [voice UI check](../tests/js/voice_ui_check.js) forces late replies after reopening Talk and switching chats. [Backend tests](../tests/test_talk_turn.py) cover a lost client and remote review.

## Faster browser actions

The browser checks for a visible effect before advancing. On ordinary inputs, check that the field actually received the text. Shorten the wait for a verified plain field, retain the longer window for declared suggestions, and avoid picking a matching option that was visible before typing. When equally strong matches appear, leave them unselected. For a delayed click, look again without clicking twice. A batch pauses if a click has no visible effect, the browser cannot read its effect, or an option needs a decision.

[The Chromium probe](../tests/browser_latency.py) timed individual actions against a local fixture on this Mac. Each iteration checks field contents, click output, the newly added result, the next snapshot and the exact scroll position. These earlier medians used five samples before each change and seven after the speed work, before the stricter batch checks below. The automatic suggestion baseline was measured after the click and scroll changes, before optimizing text input with suggestions enabled.

| Action | Earlier median | Updated median |
| --- | ---: | ---: |
| Type in a plain field with automatic suggestions | 3,060 ms | 623 ms |
| Type with suggestions disabled | 1,525 ms | 318 ms |
| Click and read the echoed value | 1,218 ms | 717 ms |
| Click and read the newly added result | 1,219 ms | 721 ms |
| Scroll and check position | 867 ms | 312 ms |

These measurements exclude model generation, external network latency and browser launch. Launch and first navigation varied from under a second to over five seconds during development. Fresh snapshots took only a few milliseconds here, so CodeRunner still reads the page. Sites that create suggestions late without any autocomplete hints can still require another look. A change somewhere on the page does not by itself prove the intended action succeeded.

When a batch clicks a text box immediately before typing in that same box, the type action handles focus. This avoids a redundant click and the pause it can cause. A different control, a different tab or a non-text control cannot use this shortcut. A new page tells the model to use the new control numbers. A stale number cannot authorize a click on a different page. The [workflow checks](personal-assistant-results.md#latest-result) covered that earlier build.

## Confirming a click before continuing

A loopback Chromium test reproduced a false success. The page's queue count changed between the snapshot and a click that did nothing. The assistant then typed into the next field. The field now stays empty and the batch returns the observed changes for review.

For a batch to advance past a click on the same page, the broker now checks the same control's checked, expanded, selected or pressed state against the observation before the click. It reuses the pointer checks and accessibility tree. If a checkbox has already changed, CodeRunner stops before clicking it. A delayed toggle gets a second observation without another click. A new page still ends the batch so its controls can be read afresh.

With these checks enabled, seven more loopback samples on this Mac gave medians of 627 ms to type, 725 ms for the echo click, 725 ms for the result click and 316 ms to scroll. These timings cover the individual browser actions. They exclude the time a model might spend reviewing a paused batch.

The tradeoff is an extra decision when a button changes only other content, such as a result list. Even a confirmed toggle cannot establish that a purchase or form submission succeeded. The [browser regressions](../tests/test_browser.py) use local fixtures. The [agent tests](../tests/test_agent.py) use scripted replies to check that a paused batch also stops later calls planned in the same reply.

## What to test next

| Priority | Proposed change | Test before adoption |
| --- | --- | --- |
| 1 | Verify a dialog linked to its trigger before continuing a batch. | Try an unrelated pop-up, a replaced field and a dialog that opens late. Require a fresh decision when the relationship is unclear. |
| 2 | Number ambiguous targets in the sandbox only when clarification is needed. Bind each badge to the current view and control, and accept a short spoken or typed selection locally. | Try duplicate labels, reordered rows, a switched tab and an expired choice. A stale number must do nothing. A selection never grants approval to send or pay. Measure avoided model calls and wrong-target actions. |
| 3 | Start local transcription during a pause. CodeRunner uses hold-to-talk, so first measure whether speculative work pays for itself. | Compare release-to-transcript and release-to-first-visible-action at the median and 95th percentile. Split cold and warm runs. Include resumed speech, silence and low-memory pressure. No speculative task, screenshot or remote request. |

Keep the sandbox boundary and automatic hardware selection. Desktop-wide control would expand permissions and change what a user expects to share. Existing URL recipes and the scheduler also cover much of the recurring-work use case.
