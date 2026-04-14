"""FallbackAgent — orchestrates fallback detection and response generation.

Coordinates three components:
  Trigger    (T4.1): detects which condition fired (or None)
  Summarizer (T4.2): generates a context summary via LLM
  Calendar   (T4.3): generates booking link and available slots

Returns a FallbackResponse if any trigger condition is met, None otherwise.
"""

from models import FallbackResponse
from agents.fallback.calendar import generate_available_slots, generate_calendar_link
from agents.fallback.summarizer import summarize_context
from agents.fallback.trigger import DEFAULT_THRESHOLD, detect_trigger


class FallbackAgent:
    """Detects fallback conditions and generates a calendar booking response.

    Args:
        employee_name: Used to build the calendar link. Defaults to 'allen-p'.
        threshold:     Score below which low_confidence fallback fires. Defaults to 0.75.
    """

    def __init__(
        self,
        employee_name: str = "allen-p",
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.employee_name = employee_name
        self.threshold = threshold

    def handle(
        self,
        query: str,
        final_score: float | None = None,
        error: Exception | None = None,
        response: str | None = None,
        query_intent: str | None = None,
    ) -> FallbackResponse | None:
        """Evaluate trigger conditions and return a FallbackResponse if needed.

        Args:
            query:        The user's query.
            final_score:  Evaluation score from EvaluatorAgent, or None.
            error:        Any exception raised during pipeline execution, or None.
            response:     Attempted response text, used for context summary.
            query_intent: Intent from the LLM classifier ('booking', 'knowledge', etc.).
                          Passed through to detect_trigger so 'booking' fires user_request.

        Returns:
            FallbackResponse if a trigger condition is met, None otherwise.
        """
        trigger_reason = detect_trigger(
            query,
            final_score=final_score,
            error=error,
            threshold=self.threshold,
            query_intent=query_intent,
        )

        if trigger_reason is None:
            return None

        context_summary = summarize_context(query, response)
        calendar_link = generate_calendar_link(self.employee_name)
        available_slots = generate_available_slots()

        return FallbackResponse(
            trigger_reason=trigger_reason,
            context_summary=context_summary,
            calendar_link=calendar_link,
            available_slots=available_slots,
        )
