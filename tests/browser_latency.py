"""Time verified browser turns with real Chromium on loopback. No model, login or external website."""
import argparse
import asyncio
import json
import statistics
import time

from test_browser import RealBrowserTests


async def measure(repeats, pick=True):
    fixture = RealBrowserTests("test_end_to_end")
    await fixture.asyncSetUp()
    results = {}
    broker = fixture.broker

    async def timed(name, action):
        start = time.perf_counter()
        result = await action
        elapsed = round(1000 * (time.perf_counter() - start), 1)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", name))
        results.setdefault(name, []).append(elapsed)
        return result

    try:
        first = await timed("launch_and_open", broker.navigate(fixture.base + "/"))
        fixture.assertEqual(first["title"], "Fixture shop")
        refs = fixture.refs()
        for i in range(repeats):
            word = f"sample {i}"
            await timed("type", broker.type(refs["Query"], word, pick=pick))
            fixture.assertEqual(await fixture.page("document.querySelector('[name=q]').value"), word)
            click = await timed("click", broker.click(refs["Echo"]))
            fixture.assertIn(f"+ echo {word}", click["changes"])
            change = await timed("append", broker.click(refs["More results"]))
            fixture.assertIn(f'button "Result {i + 1}"', change["changes"])
            snap = await timed("snapshot", broker.snapshot())
            fixture.assertIn(f"echo {word}", snap["content"])
            fixture.assertFalse(snap["changed"])
        await timed("navigate", broker.navigate(fixture.base + "/controls"))
        for i in range(repeats):
            scroll = await timed("scroll", broker.scroll("down" if i % 2 == 0 else "up", 360))
            fixture.assertTrue(scroll["scrolled"])
            fixture.assertEqual(await fixture.page("scrollY"), 360 if i % 2 == 0 else 0)
        return {k: {"samples_ms": v, "median_ms": statistics.median(v)} for k, v in results.items()}
    finally:
        await fixture.asyncTearDown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pick", action=argparse.BooleanOptionalAction, default=True,
                        help="Check for suggestions after typing, as the agent does by default")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(asyncio.run(measure(args.repeats, pick=args.pick))))
