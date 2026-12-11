"""Relationship taxonomy between a corporate and a technology company.

Ordered from weakest to strongest commitment. When a text supports more than one
label, the strongest *completed* relationship wins (e.g. a PoC that turned into a
rollout is an implementation).
"""

LABELS = [
    "mention",         # named together, no business relationship stated
    "partnership",     # announced partnership or collaboration, no deployment
    "poc",             # pilot / proof of concept / trial
    "implementation",  # production rollout or customer relationship
    "investment",      # corporate (or its VC arm) invests in the startup
    "acquisition",     # corporate acquires the startup (completed or signed)
]

ABSTAIN = "unclear"  # model is not confident enough; goes to human review

DEFINITIONS = {
    "mention": "Both companies are named, but no business relationship between them is stated "
               "(e.g. listed side by side, compared, or attending the same event).",
    "partnership": "An announced partnership, alliance or collaboration, with no stated pilot "
                   "or production deployment.",
    "poc": "A pilot, proof of concept, trial or test phase of the startup's technology at the corporate.",
    "implementation": "The corporate uses the startup's technology in production, signed it as a "
                      "customer, or rolled it out beyond a pilot.",
    "investment": "The corporate or its venture arm invested in the startup (minority stake, funding round).",
    "acquisition": "The corporate acquired, or signed an agreement to acquire, the startup.",
}

# Rules for hard cases, shared by the prompt and the README.
EDGE_RULES = [
    "Plans, talks, rumours or failed deals are NOT the relationship: 'plans to acquire' or "
    "'talks collapsed' is at most a mention.",
    "If a pilot led to a rollout, label implementation.",
    "If a corporate VC arm invested, label investment, not partnership.",
    "Use the relationship between the two named companies only, not third parties.",
]
