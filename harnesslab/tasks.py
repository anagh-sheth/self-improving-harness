"""Versioned benchmark of small integer-valued data and market-data kernels."""

from dataclasses import dataclass
from itertools import product
import random

from .expression import compile_expression


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    family: str
    requirement: str
    names: tuple
    domains: tuple
    starter: str
    reference: str
    public: tuple

    def examples(self):
        solve = compile_expression(self.reference, self.names)
        return tuple((dict(zip(self.names, row)), solve(dict(zip(self.names, row)))) for row in self.public)

    def private_cases(self):
        # Cover every domain corner, then sample interior values deterministically.
        rng = random.Random(self.id)
        rows = set(product(*[(low, high) for low, high in self.domains]))
        for _ in range(48):
            rows.add(tuple(rng.randint(low, high) for low, high in self.domains))
        return tuple(row for row in sorted(rows) if row not in self.public)


def task(id, split, family, requirement, domains, starter, reference, public):
    names, bounds = zip(*domains.items())
    return Task(id, split, family, requirement, names, bounds, starter, reference, public)


SIGNED = (-100, 100)
NONNEGATIVE = (0, 100)
POSITIVE = (1, 100)
TASKS = (
    task("signed-remainder", "dev", "rounding", "Return the remainder of x / m with the sign of x.",
         dict(x=SIGNED, m=POSITIVE), "x % m", "x % m if x >= 0 else -(-x % m)", ((11, 4), (-11, 4))),
    task("bucket-ceiling", "dev", "rounding", "Return the smallest integer multiple of step at least x.",
         dict(x=SIGNED, step=POSITIVE), "x // step * step", "-(-x // step) * step", ((12, 4), (11, 4), (-11, 4))),
    task("reserve-cap", "dev", "bounds", "Return spendable inventory after reserving reserve units, capped at cap, and floored at zero.",
         dict(stock=NONNEGATIVE, reserve=NONNEGATIVE, cap=NONNEGATIVE), "min(stock - reserve, cap)",
         "max(0, min(stock - reserve, cap))", ((18, 4, 10), (2, 4, 10))),
    task("soft-threshold", "dev", "bounds", "Shrink the magnitude of x by threshold toward zero. Preserve its sign and never cross zero.",
         dict(x=SIGNED, threshold=NONNEGATIVE), "x - threshold", "max(0, x-threshold) if x >= 0 else min(0, x+threshold)",
         ((12, 7), (-12, 7), (4, 7))),
    task("crossed-book", "dev", "market-data", "Return the spread in whole ticks, rounded up. Return -1 for a crossed book (ask below bid).",
         dict(bid=SIGNED, ask=SIGNED, tick=POSITIVE), "(ask-bid)//tick",
         "-((bid-ask)//tick) if ask >= bid else -1", ((30, 38, 5), (30, 30, 5), (30, 28, 5))),
    task("fee-rebate", "dev", "market-data", "Compute floor(gross * rate / 100) for positive rate. For negative rate, compute the rebate magnitude using floor and return its negative.",
         dict(gross=NONNEGATIVE, rate=SIGNED), "gross*rate//100",
         "gross*rate//100 if rate >= 0 else -(gross*(-rate)//100)", ((50, 3), (50, -3))),
    task("stale-sample", "dev", "state", "Return current if now-last_seen is at most ttl, otherwise return fallback. Future timestamps also use fallback.",
         dict(now=SIGNED, last_seen=SIGNED, ttl=NONNEGATIVE, current=SIGNED, fallback=SIGNED),
         "current if now-last_seen <= ttl else fallback",
         "fallback if last_seen > now else (current if now-last_seen <= ttl else fallback)",
         ((16, 10, 6, 30, -1), (16, 17, 6, 30, -1))),
    task("overflow-window", "dev", "state", "Return the forward distance from start to end on a circular counter of size size.",
         dict(start=NONNEGATIVE, end=NONNEGATIVE, size=POSITIVE), "end-start", "(end-start)%size",
         ((8, 2, 10), (2, 8, 10))),
    task("nearest-tick", "validation", "rounding", "Round nonnegative x to the nearest multiple of tick, breaking ties upward.",
         dict(x=NONNEGATIVE, tick=POSITIVE), "x//tick*tick", "((2*x+tick)//(2*tick))*tick", ((15, 10), (14, 10), (10, 3))),
    task("bounded-fill", "validation", "market-data", "Return the maximum additional fill allowed by want, liquidity, and remaining position limit, floored at zero.",
         dict(want=NONNEGATIVE, liquidity=NONNEGATIVE, position=SIGNED, limit=NONNEGATIVE),
         "min(min(want, liquidity), limit-position)", "max(0, min(min(want, liquidity), limit-position))",
         ((9, 8, 3, 7), (9, 8, 8, 7))),
    task("inclusive-window", "validation", "state", "Return the number of integer indices in intersection of [a,b] and [c,d]. Reversed ranges are empty.",
         dict(a=SIGNED, b=SIGNED, c=SIGNED, d=SIGNED), "min(b,d)-max(a,c)", "max(0,min(b,d)-max(a,c)+1)",
         ((1, 3, 3, 5), (8, 3, 4, 6))),
    task("signed-cap", "validation", "bounds", "Clamp x to the interval [-down, up].",
         dict(x=SIGNED, down=NONNEGATIVE, up=NONNEGATIVE), "min(x, up)", "max(-down,min(x, up))",
         ((-20, 10, 8), (20, 10, 8), (3, 10, 8))),
    task("lot-count", "test", "rounding", "Convert a signed share count to a signed count of complete lots, discarding partial lots toward zero.",
         dict(shares=SIGNED, lot=POSITIVE), "shares//lot", "shares//lot if shares >= 0 else -(-shares//lot)",
         ((14, 5), (-14, 5), (2, 5))),
    task("odd-tick", "test", "rounding", "Round x up to a lattice anchored at offset with spacing tick. Return the smallest such lattice point at least x.",
         dict(x=SIGNED, offset=SIGNED, tick=POSITIVE), "offset+(x-offset)//tick*tick",
         "offset-((offset-x)//tick)*tick", ((10, 1, 4), (-10, 1, 4), (1, 1, 4))),
    task("daily-limit", "test", "bounds", "Clamp requested positive usage to remaining daily cap. Any nonpositive request or nonpositive headroom yields zero.",
         dict(requested=SIGNED, used=NONNEGATIVE, cap=NONNEGATIVE), "min(requested, cap-used)",
         "max(0,min(requested, cap-used))", ((5, 9, 7), (-5, 1, 9), (5, 1, 9))),
    task("basis-points", "test", "market-data", "Return floor((ending - entry) * 10000 / entry), capped above at ceiling.",
         dict(ending=NONNEGATIVE, entry=POSITIVE, ceiling=NONNEGATIVE), "(ending-entry)*10000//entry",
         "min(ceiling,(ending-entry)*10000//entry)", ((11, 10, 400), (9, 10, 400))),
    task("latency-credit", "test", "state", "Return threshold minus elapsed if elapsed is within [0,threshold]. Otherwise return -1.",
         dict(start=SIGNED, end=SIGNED, threshold=NONNEGATIVE), "threshold-(end-start)",
         "-1 if end < start else (threshold-(end-start) if end-start <= threshold else -1)",
         ((10, 15, 7), (10, 9, 7), (10, 22, 7))),
    task("queue-cycle", "test", "state", "Increment index by delta modulo size, returning the new index from zero through size minus one.",
         dict(index=NONNEGATIVE, delta=SIGNED, size=POSITIVE), "index+delta", "(index+delta)%size",
         ((2, -4, 10), (8, 4, 10))),
    task("penalty-band", "test", "bounds", "Return the number of units by which x is outside the inclusive band [center-width, center+width].",
         dict(x=SIGNED, center=SIGNED, width=NONNEGATIVE), "abs(x-center)-width", "max(0,abs(x-center)-width)",
         ((4, 0, 10), (15, 0, 10), (-15, 0, 10))),
    task("two-sided-spread", "test", "market-data", "Return the full nonnegative bid-ask spread in basis points of the positive midpoint, rounded down. Return zero if ask is below bid.",
         dict(bid=POSITIVE, ask=POSITIVE), "(ask-bid)*10000//(ask+bid)",
         "max(0,(ask-bid)*20000//(ask+bid))", ((8, 12), (12, 8), (10, 10))),
    task("buffer-slack", "dev", "state", "Return distance from a target. Return zero for a value within inclusive tolerance, otherwise return the absolute distance.",
         dict(value=SIGNED, target=SIGNED, tolerance=NONNEGATIVE), "abs(value-target)",
         "abs(value-target) if abs(value-target) > tolerance else 0", ((4, 7, 3), (4, 7, 2))),
    task("partial-blocks", "dev", "rounding", "Return the number of positive-size blocks needed for count items. Partial blocks require a full block.",
         dict(count=NONNEGATIVE, block=POSITIVE), "count//block", "-(-count//block)", ((7, 3), (6, 3), (0, 3))),
    task("two-stage-clip", "dev", "bounds", "Offset x by bias and clamp it between zero and cap.",
         dict(x=SIGNED, bias=SIGNED, cap=NONNEGATIVE), "max(0,x+bias)", "min(cap,max(0,x+bias))", ((20, 3, 4), (-4, 1, 20))),
    task("reprice-floor", "dev", "market-data", "Decrease price by adjustment, then round down to a multiple of tick. Floor the result at zero.",
         dict(price=NONNEGATIVE, adjustment=NONNEGATIVE, tick=POSITIVE), "(price-adjustment)//tick*tick",
         "max(0,(price-adjustment)//tick*tick)", ((12, 4, 3), (1, 4, 3))),
    task("bounded-excess", "validation", "bounds", "Return the absolute excess above threshold, capped at cap. Values within threshold yield zero.",
         dict(x=SIGNED, threshold=NONNEGATIVE, cap=NONNEGATIVE), "min(cap,abs(x)-threshold)",
         "max(0,min(cap,abs(x)-threshold))", ((20, 3, 4), (1, 9, 2))),
    task("forward-slot", "validation", "state", "Return the first index strictly greater than x divisible by d.",
         dict(x=SIGNED, d=POSITIVE), "-(-x//d)*d", "(x//d+1)*d", ((8, 4), (7, 4), (-8, 4))),
    task("rebate-guard", "validation", "market-data", "Return the positive spread multiplied by size. If bid is greater than ask, return zero.",
         dict(bid=SIGNED, ask=SIGNED, size=NONNEGATIVE), "(ask-bid)*size", "max(0,ask-bid)*size",
         ((7, 10, 2), (10, 7, 2))),
    task("minimum-chunks", "validation", "rounding", "Return the count of complete chunks. Treat any negative length as zero.",
         dict(length=SIGNED, chunk=POSITIVE), "length//chunk", "max(0,length//chunk)", ((6, 2), (-1, 3))),
    task("stride-boundary", "test", "rounding", "Round x down to the largest point of the form anchor+n*stride. The integer n can be negative.",
         dict(x=SIGNED, anchor=SIGNED, stride=POSITIVE), "x//stride*stride",
         "anchor+(x-anchor)//stride*stride", ((11, 1, 4), (-11, 1, 4), (1, 1, 4))),
    task("discount-cap", "test", "market-data", "Return cost after subtracting the smaller of discount and ceiling. Floor the result at zero.",
         dict(cost=NONNEGATIVE, discount=NONNEGATIVE, ceiling=NONNEGATIVE), "cost-min(discount,ceiling)",
         "max(0,cost-min(discount,ceiling))", ((5, 8, 6), (8, 5, 3))),
    task("rotate-backward", "test", "state", "Move pos backwards by delta in a ring of length n and return an index in [0,n-1]. Negative delta moves forwards.",
         dict(pos=NONNEGATIVE, delta=SIGNED, n=POSITIVE), "(pos+delta)%n", "(pos-delta)%n", ((1, 3, 4), (1, -3, 4), (2, 0, 3))),
    task("scale-ceiling", "test", "rounding", "Compute the smallest integer at least x*n/d for signed x and positive n,d.",
         dict(x=SIGNED, n=POSITIVE, d=POSITIVE), "x*n//d", "-(-x*n//d)", ((7, 3, 4), (-7, 3, 4), (8, 3, 4))),
    task("saturating-move", "test", "bounds", "Add delta to x. Clamp the result to the interval [0,upper].",
         dict(x=SIGNED, delta=SIGNED, upper=NONNEGATIVE), "max(0,x+delta)", "min(upper,max(0,x+delta))",
         ((7, 3, 8), (1, -8, 8), (1, 2, 8))),
    task("clock-age", "test", "state", "Return age now-moment, returning zero if moment is in the future and limit if age exceeds limit.",
         dict(now=SIGNED, moment=SIGNED, limit=NONNEGATIVE), "min(now-moment,limit)", "max(0,min(now-moment,limit))",
         ((10, 12, 9), (10, 0, 7), (10, 6, 9))),
    task("integer-weight", "test", "rounding", "Multiply signed x by scale and divide by unit, truncating the result toward zero.",
         dict(x=SIGNED, scale=NONNEGATIVE, unit=POSITIVE), "x*scale//unit",
         "x*scale//unit if x >= 0 else -(-x*scale//unit)", ((3, 5, 2), (-3, 5, 2), (-4, 5, 2))),
    task("midpoint-clamp", "test", "market-data", "Return the floor of the midpoint of bid and ask minus mark, capped symmetrically to [-limit,limit].",
         dict(bid=SIGNED, ask=SIGNED, mark=SIGNED, limit=NONNEGATIVE), "min(limit,(bid+ask)//2-mark)",
         "max(-limit,min(limit,(bid+ask)//2-mark))", ((8, 12, 16, 4), (8, 13, 5, 4), (8, 12, 11, 4))),
    task("exclusive-gap", "test", "bounds", "Return the number of integers strictly between a and b, independent of argument order.",
         dict(a=SIGNED, b=SIGNED), "abs(a-b)", "max(0,abs(a-b)-1)", ((5, 9), (9, 5), (1, 1))),
    task("scaled-offset", "test", "market-data", "Multiply the distance trade-mark by quantity. Return zero for a negative result.",
         dict(trade=SIGNED, mark=SIGNED, quantity=NONNEGATIVE), "(trade-mark)*quantity", "max(0,(trade-mark)*quantity)",
         ((9, 10, 2), (9, 8, 2))),
    task("inclusive-gap", "test", "state", "Return the number of integer indices in [first,last], or zero if first exceeds last.",
         dict(first=SIGNED, last=SIGNED), "max(0,last-first)", "max(0,last-first+1)", ((1, 3), (3, 1), (4, 4))),
    task("clamped-negation", "test", "bounds", "Negate the signed change and cap the result to [-cap,cap].",
         dict(change=SIGNED, cap=NONNEGATIVE), "min(cap,-change)", "max(-cap,min(cap,-change))",
         ((-10, 4), (10, 4), (0, 4))),
)
