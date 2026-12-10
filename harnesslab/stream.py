"""Stateful market-data fixtures with independent Python oracles."""

from dataclasses import dataclass
from functools import cache
import random

from .expression import compile_expression

FIELDS = ("value", "limit", "kind", "fresh")
# The task runner sets state to the previous output at each event.
NAMES = ("state", *FIELDS)
DOMAINS = ((-10000, 10000), (-32, 32), (1, 32), (0, 2), (0, 1))


def fold(program, inputs):
    state = inputs["initial"]
    output = []
    for event in inputs["events"]:
        values = dict(zip(FIELDS, event))
        state = program(values | {"state": state})
        output.append(state)
    return output


@dataclass(frozen=True)
class StreamTask:
    id: str
    split: str
    family: str
    requirement: str
    starter: str
    oracle: str
    initial: int

    names = NAMES
    domains = DOMAINS

    @property
    def public(self):
        return self.cases(True)

    def examples(self):
        return [(stream, self.expected(stream)) for stream in self.public]

    def private_examples(self):
        return [(stream, self.expected(stream)) for stream in self.cases(False)]

    def compile(self, expression):
        program = compile_expression(expression, self.names)
        return lambda inputs: fold(program, inputs)

    @cache
    def cases(self, public):
        rng = random.Random(self.id + (":example" if public else ":verification"))
        # Public fixtures expose mixed event types, duplicates and crossing bounds.
        boundary = [
            [(15, 7, 0, 0), (-5, 4, 1, 1), (22, 5, 2, 1), (-13, 3, 0, 1)],
            [(-9, 2, 0, 1), (19, 12, 0, 1), (-12, 5, 1, 0)],
            [(0, 1, 2, 0), (3, 3, 1, 1), (-3, 3, 2, 1)],
            [(32, 1, 2, 1), (-32, 32, 0, 1), (0, 3, 1, 1), (4, 2, 0, 0)],
        ]
        if public:
            return tuple({"initial": self.initial, "events": events} for events in boundary[:3])
        cases = [{"initial": self.initial, "events": []},
                 {"initial": self.initial, "events": boundary[3]}]
        for _ in range(20):
            events = [
                (rng.randint(-32, 32), rng.randint(1, 32), rng.randrange(3), rng.randrange(2))
                for _ in range(rng.randint(4, 14))
            ]
            cases.append({"initial": rng.randint(-16, 16), "events": events})
        return tuple(cases)

    def expected(self, inputs):
        return fold(ORACLES[self.oracle], inputs)


def capped_add(v):
    return min(v["limit"], max(-v["limit"], v["state"] + v["value"]))


def new_value(v):
    if v["fresh"]:
        return v["value"]
    return v["state"]


def lot_accumulator(v):
    quantity, size = v["value"], v["limit"]
    return v["state"] + (-1 if quantity < 0 else 1) * (abs(quantity) // size)


def next_slot(v):
    return (v["state"] + v["value"]) % v["limit"]


def release_reservation(v):
    if v["kind"] == 2:
        return 0
    if not v["fresh"]:
        return v["state"]
    return max(0, v["state"] - abs(v["value"]))


def bounded_set(v):
    return min(v["limit"], max(0, v["value"]))


def count_nonstale(v):
    return v["state"] + int(bool(v["fresh"]) and v["kind"] == 1)


def peak_draw(v):
    return max(v["state"], min(v["limit"], abs(v["value"])))


def signed_adjustment(v):
    if v["kind"] == 2:
        return v["value"]
    direction = 1 if v["kind"] == 0 else -1
    return v["state"] + direction * abs(v["value"])


def replay_once(v):
    if v["kind"] == 2:
        return 0
    return v["state"] + (v["value"] if v["fresh"] else 0)


def recover_level(v):
    if v["kind"] == 2:
        return max(0, v["value"])
    if v["kind"] == 0:
        return max(0, v["state"] + v["value"])
    return v["state"]


def stale_margin(v):
    if not v["fresh"]:
        return v["state"]
    delta = max(0, abs(v["value"]) - v["limit"])
    return v["state"] + delta


ORACLES = {function.__name__: function for function in (
    capped_add, new_value, lot_accumulator, next_slot, release_reservation, bounded_set,
    count_nonstale, peak_draw, signed_adjustment, replay_once, recover_level, stale_margin,
)}

STREAM_TASKS = (
    StreamTask("capped-inventory", "dev", "position", "Add signed value and clamp the resulting position to [-limit, limit].", "min(limit,state+value)", "capped_add", 2),
    StreamTask("latest-snapshot", "dev", "snapshot", "For a fresh event replace state with value. A stale event preserves state.", "value", "new_value", 11),
    StreamTask("signed-lots", "dev", "rounding", "Add value/limit lots to state, truncating the signed lot count toward zero.", "state + value//limit", "lot_accumulator", 0),
    StreamTask("ring-index", "dev", "position", "Advance state by signed value in a ring of size limit. Return an index from 0 through limit-1.", "state+value", "next_slot", 3),
    StreamTask("exposure-ceiling", "dev", "snapshot", "Replace state with value, clipped to [0, limit].", "min(limit,value)", "bounded_set", 0),
    StreamTask("trade-counter", "dev", "counting", "Count only events with kind=1 and fresh=1.", "state + (kind == 1)", "count_nonstale", 6),
    StreamTask("inventory-bound", "validation", "position", "Add signed value and clip the position between negative limit and positive limit.", "max(-limit,state+value)", "capped_add", -7),
    StreamTask("margin-peak", "validation", "snapshot", "Accumulate the maximum of state and abs(value) capped at limit.", "max(state,abs(value))", "peak_draw", 0),
    StreamTask("offset-ring", "validation", "position", "Move by value positions from state on a circular counter of size limit.", "abs(state+value)%limit", "next_slot", -2),
    StreamTask("signed-lot-flow", "validation", "rounding", "Accumulate signed complete lots of size limit. Incomplete lots are discarded toward zero.", "state+abs(value)//limit", "lot_accumulator", 8),
    # Each holdout family represents a different multi-event behavioral contract.
    StreamTask("cancel-release", "test", "cancellation", "Kind 2 resets to zero. On other fresh events, subtract abs(value) from state, floored at zero. Stale non-reset events preserve state.", "max(0,state-abs(value))", "release_reservation", 14),
    StreamTask("late-cancel", "test", "cancellation", "Kind 2 resets state even if stale. Otherwise fresh events debit abs(value) without crossing zero. Ignore stale events.", "0 if kind == 2 else max(0,state-abs(value))", "release_reservation", 3),
    StreamTask("signed-ledger", "test", "side-routing", "For kind 0 add abs(value); for kind 1 subtract abs(value); for kind 2 set state to value.", "state+value if kind == 0 else state-value", "signed_adjustment", -4),
    StreamTask("signed-ledger-snapshot", "test", "side-routing", "Kind 2 replaces state with signed value. Kind 0 credits the amount abs(value). Kind 1 debits that amount.", "state+abs(value) if kind == 0 else state-abs(value)", "signed_adjustment", 8),
    StreamTask("idempotent-fill", "test", "deduplication", "Kind 2 resets to zero. Otherwise add signed value only if fresh=1. Keep state for replays.", "0 if kind == 2 else state+value", "replay_once", 0),
    StreamTask("replay-cutoff", "test", "deduplication", "Reset on kind 2. For other events, fresh means the signed value is applied, stale means the event has no effect.", "state+value if fresh else state", "replay_once", -5),
    StreamTask("book-recovery", "test", "book-rebuild", "Kind 2 is a snapshot: replace state with max(0,value). Kind 0 adds signed value to the current state floored at zero. Kind 1 leaves state alone.", "max(0,value) if kind == 2 else max(0,state+value)", "recover_level", 2),
    StreamTask("depth-restore", "test", "book-rebuild", "Replace state with nonnegative value on kind 2. Only kind 0 applies a signed change, floored at zero. Keep state for kind 1.", "max(0,value) if kind == 2 else state+value", "recover_level", 8),
    StreamTask("margin-excess", "test", "risk-filter", "Add abs(value)-limit to state only for fresh events above the absolute limit. Other events do not affect state.", "state+max(0,abs(value)-limit)", "stale_margin", 3),
    StreamTask("late-margin", "test", "risk-filter", "Ignore stale events. For fresh events, accumulate the nonnegative excess of abs(value) over limit.", "state+(abs(value)-limit if fresh else 0)", "stale_margin", 0),
)
