"""Style feature extractor for the Digital Clone system.

Extracts 11 quantifiable communication style features from a list of
EmailMessage objects. All features are scalar floats — numerical or
vectorizable — as required for downstream embedding generation.

Features extracted (aligned with StyleProfile.style_features schema):
  avg_sentence_length     — average words per sentence across all emails
  vocabulary_richness     — unique words / total words (type-token ratio)
  formality_score         — formal word hits / (formal + informal hits)
  punctuation_density     — punctuation marks / total words
  capitalization_rate     — uppercase letters / total alpha characters
  response_length_mean    — average email body length in words
  question_frequency      — average question marks per email
  exclamation_frequency   — average exclamation marks per email
  greeting_frequency      — fraction of emails starting with a greeting
  closing_frequency       — fraction of emails ending with a closing phrase
  technical_term_density  — technical terms / total words
"""

import re
import string
from collections import Counter

from models import EmailMessage

# ──────────────────────────────────────────────
# Word lists
# ──────────────────────────────────────────────

_GREETING_WORDS: frozenset[str] = frozenset({
    "hi", "hello", "dear", "hey", "greetings", "good",
})

_CLOSING_WORDS: frozenset[str] = frozenset({
    "thanks", "thank", "regards", "sincerely", "cheers", "best",
    "bye", "warmly", "respectfully", "cordially",
})

_FORMAL_WORDS: frozenset[str] = frozenset({
    "therefore", "consequently", "furthermore", "however", "moreover",
    "regarding", "pursuant", "hereby", "enclosed", "attached", "please",
    "sincerely", "appreciate", "respectfully", "accordingly", "henceforth",
    "aforementioned", "herein", "whereby", "therein", "wherein", "herewith",
})

_INFORMAL_WORDS: frozenset[str] = frozenset({
    "yeah", "yep", "ok", "okay", "gonna", "wanna", "gotta", "btw", "asap",
    "fyi", "lol", "nope", "cool", "awesome", "hey", "guys", "basically",
    "stuff", "whatever", "anyways",
})

# Energy trading + general business technical vocabulary (Enron domain)
_TECHNICAL_TERMS: frozenset[str] = frozenset({
    "contract", "trading", "schedule", "price", "market", "analysis",
    "report", "system", "process", "data", "pipeline", "transaction",
    "revenue", "budget", "forecast", "allocation", "derivative",
    "futures", "hedging", "portfolio", "compliance", "regulatory",
    "capacity", "volume", "margin", "risk", "exposure", "position",
    "settlement", "counterparty", "delivery", "transmission", "gas",
    "energy", "power", "electricity", "load", "demand", "supply",
    "invoice", "payment", "approval", "project", "deadline",
})


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────

def _alpha_words(text: str) -> list[str]:
    """Return lowercase alphabetic tokens from text (strips punctuation)."""
    return re.findall(r"[a-zA-Z']+", text.lower())


def _sentences(text: str) -> list[str]:
    """Split text into non-empty sentences on `.`, `?`, `!`."""
    parts = re.split(r"[.!?]+", text)
    return [s.strip() for s in parts if s.strip()]


def _avg_sentence_length(bodies: list[str]) -> float:
    """Average words per sentence across all email bodies."""
    lengths: list[int] = []
    for body in bodies:
        for sent in _sentences(body):
            word_count = len(sent.split())
            if word_count > 0:
                lengths.append(word_count)
    return sum(lengths) / len(lengths) if lengths else 0.0


def _vocabulary_richness(bodies: list[str]) -> float:
    """Type-token ratio: unique words / total words across all bodies."""
    all_words: list[str] = []
    for body in bodies:
        all_words.extend(_alpha_words(body))
    if not all_words:
        return 0.0
    return len(set(all_words)) / len(all_words)


def _formality_score(bodies: list[str]) -> float:
    """Ratio of formal word hits to total formal + informal hits.

    Returns 0.5 (neutral) when no formal or informal words are found.
    """
    formal_count = 0
    informal_count = 0
    for body in bodies:
        words = _alpha_words(body)
        formal_count += sum(1 for w in words if w in _FORMAL_WORDS)
        informal_count += sum(1 for w in words if w in _INFORMAL_WORDS)
    total = formal_count + informal_count
    return formal_count / total if total > 0 else 0.5


def _punctuation_density(bodies: list[str]) -> float:
    """Punctuation characters per word across all bodies."""
    punct_count = 0
    word_count = 0
    for body in bodies:
        punct_count += sum(1 for c in body if c in string.punctuation)
        word_count += len(body.split())
    return punct_count / word_count if word_count > 0 else 0.0


def _capitalization_rate(bodies: list[str]) -> float:
    """Fraction of alphabetic characters that are uppercase."""
    upper = 0
    alpha = 0
    for body in bodies:
        for c in body:
            if c.isalpha():
                alpha += 1
                if c.isupper():
                    upper += 1
    return upper / alpha if alpha > 0 else 0.0


def _response_length_mean(bodies: list[str]) -> float:
    """Average email body length in words."""
    if not bodies:
        return 0.0
    return sum(len(body.split()) for body in bodies) / len(bodies)


def _question_frequency(bodies: list[str]) -> float:
    """Average number of question marks per email."""
    if not bodies:
        return 0.0
    return sum(body.count("?") for body in bodies) / len(bodies)


def _exclamation_frequency(bodies: list[str]) -> float:
    """Average number of exclamation marks per email."""
    if not bodies:
        return 0.0
    return sum(body.count("!") for body in bodies) / len(bodies)


def _greeting_frequency(bodies: list[str]) -> float:
    """Fraction of emails whose body starts with a known greeting word."""
    if not bodies:
        return 0.0
    count = 0
    for body in bodies:
        words = body.strip().split()
        if words:
            first = re.sub(r"[^a-zA-Z]", "", words[0]).lower()
            if first in _GREETING_WORDS:
                count += 1
    return count / len(bodies)


def _closing_frequency(bodies: list[str]) -> float:
    """Fraction of emails whose body ends with a known closing phrase."""
    if not bodies:
        return 0.0
    count = 0
    for body in bodies:
        words = body.strip().split()
        if words:
            # Check last 3 words for closing indicators
            last_words = {re.sub(r"[^a-zA-Z]", "", w).lower() for w in words[-3:]}
            if last_words & _CLOSING_WORDS:
                count += 1
    return count / len(bodies)


def _technical_term_density(bodies: list[str]) -> float:
    """Technical terms per word across all bodies."""
    tech_count = 0
    word_count = 0
    for body in bodies:
        words = _alpha_words(body)
        tech_count += sum(1 for w in words if w in _TECHNICAL_TERMS)
        word_count += len(words)
    return tech_count / word_count if word_count > 0 else 0.0


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def extract_features(emails: list[EmailMessage]) -> dict:
    """Extract 11 communication style features from a list of sent emails.

    Analyzes email body text to produce scalar numeric features that
    capture the employee's communication style. The output dict is
    directly usable as StyleProfile.style_features.

    Args:
        emails: List of EmailMessage objects to analyze. An empty list
                returns zero/default values for all features.

    Returns:
        Dict mapping 11 feature names to float values.
    """
    bodies = [e.body for e in emails]
    return {
        "avg_sentence_length": _avg_sentence_length(bodies),
        "vocabulary_richness": _vocabulary_richness(bodies),
        "formality_score": _formality_score(bodies),
        "punctuation_density": _punctuation_density(bodies),
        "capitalization_rate": _capitalization_rate(bodies),
        "response_length_mean": _response_length_mean(bodies),
        "question_frequency": _question_frequency(bodies),
        "exclamation_frequency": _exclamation_frequency(bodies),
        "greeting_frequency": _greeting_frequency(bodies),
        "closing_frequency": _closing_frequency(bodies),
        "technical_term_density": _technical_term_density(bodies),
    }
