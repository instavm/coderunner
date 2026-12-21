"""Calendar arithmetic for document lookups. No clock, account or calendar access."""

from datetime import date, timedelta


def shift(start: date, amount: int, unit: str) -> date:
    """Preserve the day of the month. Do not silently pick a rollover convention."""
    if unit == "day":
        return start + timedelta(days=amount)
    if unit not in {"year", "month"}:
        raise ValueError("Use day, month or year.")
    months = amount * (12 if unit == "year" else 1)
    years, month = divmod(start.month - 1 + months, 12)
    return start.replace(year=start.year + years, month=month + 1)


def period(start: str, lengths: list[int], unit: str, timing: str | None = None) -> dict:
    """Compute the calendar boundary without assuming a contract includes or excludes it."""
    if not isinstance(start, str) or len(start) != 10 or not isinstance(lengths, list) or not 1 <= len(lengths) <= 12:
        raise ValueError("Give a YYYY-MM-DD start and 1 to 12 periods.")
    if any(type(n) is not int or not 1 <= n <= 9999 for n in lengths):
        raise ValueError("Each period must be a positive whole number up to 9999.")
    # One period has no overlap decision. Several periods still need an explicit basis.
    if timing is None and len(lengths) == 1:
        timing = "consecutive"
    if timing not in ("consecutive", "concurrent") or unit not in ("days", "months", "years"):
        raise ValueError("Choose consecutive or concurrent, in days, months or years.")
    base = date.fromisoformat(start)
    if base.isoformat() != start:
        raise ValueError("Give the start as YYYY-MM-DD.")
    ends = []
    try:
        for length in lengths:
            anchor = ends[-1] if ends and timing == "consecutive" else base
            ends.append(shift(anchor, length, unit[:-1]))
    except (ValueError, OverflowError) as exc:
        raise ValueError("No exact calendar date. Check month-end or leap-day terms and date bounds.") from exc
    end = max(ends)
    result = {"start": start, "lengths": lengths, "unit": unit, "timing": timing,
              "boundary_date": end.isoformat(),
              "next_start_if_continuous": end.isoformat()}
    if len(ends) > 1:
        result["period_end_dates"] = [value.isoformat() for value in ends]
    return result
