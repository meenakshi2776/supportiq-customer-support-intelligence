"""Rule-based priority. This is not a trained model.

The dataset has no priority labels, so priority is a visible points system.
Every point comes with a reason that the app shows to the user.
"""

import re
from dataclasses import dataclass, field

CATEGORY_POINTS = {
    "Flight cancellation": 2,
    "Baggage": 2,
    "Flight delay": 1,
    "Staff conduct": 1,
    "Customer service": 1,
    "Booking and website": 1,
    "Queues and waiting": 1,
}

# (reason shown to the user, points, pattern)
SIGNALS = [
    (
        "Mentions safety, health or a vulnerable traveller",
        4,
        r"\b(?:unsafe|injur\w+|medical\w*|medication|insulin|wheel ?chair|disab(?:led|ility)"
        r"|ambulance|hospital|allerg\w+|pregnant|infant|newborn|unaccompanied|funeral|assault\w*"
        r"|harass\w*|discriminat\w+|smell of smoke|on fire)\b",
    ),
    (
        "Customer is stranded or missing a connection",
        2,
        r"\b(?:strand\w+|stuck|miss(?:ed|ing)? (?:my |our |the |a )?(?:connect\w+|flight)"
        r"|sleep(?:ing)? (?:in|at|on) (?:the |an )?(?:airport|floor)|no hotel|overnight)\b",
    ),
    (
        "Needs an answer soon",
        1,
        r"\b(?:asap|urgent\w*|emergency|immediately|right now|tonight|today|tomorrow|help me|please help)\b",
    ),
    (
        "Problem is still unresolved after earlier contact",
        2,
        r"\b(?:on hold|hung up|hang(?:ing)? up|no (?:response|reply|answer|one (?:answers|responds))"
        r"|still (?:waiting|no|not|havent|haven't|on)|never (?:called|responded|replied|heard)"
        r"|(?:\d+|two|three|four|several|multiple) (?:calls|times|days|weeks))\b",
    ),
    (
        "Wait of two hours or more",
        1,
        r"\b(?:(?:[2-9]|[1-9]\d)\+?|two|three|four|five|six|several) ?(?:hours?|hrs?)\b",
    ),
    (
        "Asks for money back or may leave",
        1,
        r"\b(?:refund\w*|compensat\w+|reimburs\w+|lawsuit|lawyer|sue|never (?:fly|flying|again|using|book\w*)"
        r"|last time|lost (?:my|a) (?:business|customer)|switch(?:ing)? to)\b",
    ),
]
_COMPILED = [(reason, points, re.compile(pattern, re.I)) for reason, points, pattern in SIGNALS]

HIGH_FROM = 5
MEDIUM_FROM = 3


@dataclass(frozen=True)
class Priority:
    level: str
    score: int
    reasons: list[tuple[str, int]] = field(default_factory=list)


def score_priority(message: str, sentiment: str, category: str) -> Priority:
    """Score one ticket. High from 5 points, Medium from 3, otherwise Low."""
    reasons: list[tuple[str, int]] = []
    # Praise can mention "today" or "wheelchair" without needing action.
    if sentiment != "Positive":
        if sentiment == "Negative":
            reasons.append(("Negative sentiment", 1))
            if points := CATEGORY_POINTS.get(category, 0):
                reasons.append((f"Issue type: {category}", points))
        reasons += [(r, p) for r, p, pattern in _COMPILED if pattern.search(message)]
    score = sum(points for _, points in reasons)
    level = "High" if score >= HIGH_FROM else "Medium" if score >= MEDIUM_FROM else "Low"
    return Priority(level, score, reasons)
