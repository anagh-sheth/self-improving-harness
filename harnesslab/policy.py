"""Bounded search space for the control flow and context of an agent rollout."""

from dataclasses import asdict, dataclass
from itertools import product

CHOICES = {
    "feedback": ("status", "counterexamples", "full"),
    "replan_after": (0, 1, 2),
    "max_edits": (2, 3, 4),
    "retain_attempts": (1, 2),
}


@dataclass(frozen=True)
class Policy:
    feedback: str = "counterexamples"
    replan_after: int = 2
    max_edits: int = 3
    retain_attempts: int = 2

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not any(type(value) is type(option) and value == option for option in CHOICES[name]):
                raise ValueError(f"invalid value for {name}: {value!r}")

    def patch(self, edits):
        if not isinstance(edits, dict) or not 1 <= len(edits) <= 2 or not edits.keys() <= CHOICES.keys():
            raise ValueError("proposal must edit one or two known policy fields")
        candidate = Policy(**(asdict(self) | edits))
        if candidate == self:
            raise ValueError("empty policy change")
        return candidate


def policy_space():
    return [Policy(**dict(zip(CHOICES, values))) for values in product(*CHOICES.values())]
