"""Calendar link and slot generator.

Generates mock calendar booking data for the fallback response.
No LLM or external API — purely deterministic based on current date.

Real deployment would integrate with Cal.com API (optional feature O1 in spec).
For the portfolio, slots are the next n business days with AM (10:00) and
PM (14:00) UTC slots, which are typical meeting hours in US time zones.
"""

from datetime import datetime, timedelta, timezone


def generate_calendar_link(employee_name: str) -> str:
    """Generate a calendar booking URL for the given employee.

    Args:
        employee_name: Employee identifier (e.g. 'allen-p').

    Returns:
        A mock booking URL containing the employee name.
    """
    return f"https://cal.example.com/book/{employee_name}"


def generate_available_slots(n: int = 3) -> list[str]:
    """Generate available booking slots for the next n business days.

    Produces two slots per business day: 10:00 UTC (morning) and
    14:00 UTC (afternoon). Skips Saturday and Sunday.

    Args:
        n: Number of business days to generate slots for. Defaults to 3.

    Returns:
        List of slot strings in 'YYYY-MM-DD HH:MM UTC' format,
        sorted chronologically. Length is always 2×n.
    """
    slots = []
    candidate = datetime.now(tz=timezone.utc).date() + timedelta(days=1)
    days_found = 0

    while days_found < n:
        if candidate.weekday() < 5:  # Monday=0 … Friday=4
            date_str = candidate.strftime("%Y-%m-%d")
            slots.append(f"{date_str} 10:00 UTC")
            slots.append(f"{date_str} 14:00 UTC")
            days_found += 1
        candidate += timedelta(days=1)

    return slots
