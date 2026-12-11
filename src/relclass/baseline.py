"""Keyword baseline. Cheap, transparent, and the bar the LLM has to beat.

Checks the strongest relationships first, and treats negated or future phrasing
("plans to", "talks", "rumoured", "called off") as a mention, mirroring the
edge rules in taxonomy.py.
"""
from __future__ import annotations

import re

from .taxonomy import ABSTAIN

_HEDGES = r"\b(plans? to|planning to|in talks|talks (?:to|with|about|collapsed|ended)|rumou?r|considering|could|may|called off|walked away|no longer|denied)\b"

_PATTERNS = [
    ("acquisition", r"\b(acquir\w*|acquisition|takes? over|takeover|bought|buys)\b"),
    ("investment", r"\b(invest\w*|funding round|led the round|participated in|stake in|backed by|ventures? arm|series [a-d])\b"),
    ("implementation", r"\b(roll(?:ed|s)? out|rollout|in production|deploy\w*|signed .* customer|now uses|across all|company-wide|went live)\b"),
    ("poc", r"\b(pilot\w*|proof of concept|poc|trial\w*|test phase|testing)\b"),
    ("partnership", r"\b(partner\w*|collaborat\w*|alliance|joint\w*|teamed up)\b"),
]


def classify_text(text: str) -> str:
    t = text.lower()
    if re.search(_HEDGES, t):
        return "mention"
    for label, pattern in _PATTERNS:
        if re.search(pattern, t):
            return label
    return "mention" if t.strip() else ABSTAIN
