"""64-bit integer arithmetic in the steps of 32 bits XLA writes it in for a TPU, which has no wider integer: a number
is (low, high), each an int where it is known, else what `emit` made; a sum carries, a quotient by a power of two is a
shift of the magnitude, and by any other number 64 rounds of a shift and a subtraction (rounds), written out."""

import functools
from typing import NamedTuple

WORD = 1 << 32
ONES = WORD - 1
SIGN = 1 << 31

_KNOWN = {
    "add": lambda a, b: a + b & ONES, "sub": lambda a, b: a - b & ONES, "mul": lambda a, b: a * b & ONES,
    "mulhi": lambda a, b: a * b >> 32, "shl": lambda a, b: a << b & ONES, "shr": lambda a, b: a >> b,
    "or": lambda a, b: a | b, "and": lambda a, b: a & b, "xor": lambda a, b: a ^ b, "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b, "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b, "gt": lambda a, b: a > b}
_SAME = {("add", 0), ("sub", 0), ("mul", 1), ("shl", 0), ("shr", 0), ("or", 0), ("or", False), ("and", True),
         ("and", ONES), ("xor", False), ("xor", 0)}
_ALWAYS = {("mul", 0): 0, ("mulhi", 0): 0, ("mulhi", 1): 0, ("and", 0): 0, ("and", False): False, ("or", True): True,
           ("ge", 0): True, ("lt", 0): False, ("gt", ONES): False}
_TURNS = ("add", "mul", "mulhi", "or", "and", "xor", "eq", "ne")


class Steps:
    """The steps, each made once: emit(op, *operands) makes one, an operand an int, a bool or what emit gave."""

    def __init__(self, emit):
        self.emit, self.made = emit, {}

    def __call__(self, op, a, b):
        known = isinstance(a, int), isinstance(b, int)
        if all(known):
            return _KNOWN[op](a, b)
        if known[0] and op in _TURNS:
            a, b = b, a
        if isinstance(b, int):
            key = op, b
            # True == 1: a truth and a number of one are told apart by type
            for k in _SAME:
                if k == key and type(k[1]) is type(b):
                    return a
            for k, value in _ALWAYS.items():
                if k == key and type(k[1]) is type(b):
                    return value
        return self._once(op, a, b)

    def _once(self, *step):
        key = tuple((type(x), x) for x in step)
        if key not in self.made:
            self.made[key] = self.emit(*step)
        return self.made[key]

    def select(self, c, a, b):
        if isinstance(c, bool):
            return a if c else b
        return a if a is b or isinstance(a, int) and type(a) is type(b) and a == b else self._once("select", c, a, b)

    def opposite(self, c):
        return not c if isinstance(c, bool) else self._once("not", c)

    def is_negative(self, x):
        return self("ge", x[1], SIGN)

    def choose(self, c, a, b):
        return tuple(self.select(c, x, y) for x, y in zip(a, b))

    def add(self, a, b):
        low, high = self("add", a[0], b[0]), self("add", a[1], b[1])
        return low, self.select(self("lt", low, a[0]), self("add", high, 1), high)

    def negate(self, x):
        low = self("sub", 0, x[0])
        return low, self("sub", 0, self.select(self("ne", low, 0), self("add", x[1], 1), x[1]))

    def subtract(self, a, b):
        low, high = self("sub", a[0], b[0]), self("sub", a[1], b[1])
        return low, self.select(self("lt", a[0], b[0]), self("add", high, ONES), high)

    def multiply(self, a, b):
        across = self("add", self("mul", a[1], b[0]), self("mul", a[0], b[1]))
        return self("mul", a[0], b[0]), self("add", self("mulhi", a[0], b[0]), across)

    def saturate(self, x):
        """The nearest number of 32 bits with a sign: `x` where its high half repeats the sign of its low one."""
        fits = self("eq", x[1], self("sub", 0, self("shr", x[0], 31)))
        low = self.select(fits, x[0], self("add", self("shr", x[1], 31), SIGN - 1))
        return low, self("sub", 0, self("shr", low, 31))

    def equal(self, a, b):
        return self("and", self("eq", a[0], b[0]), self("eq", a[1], b[1]))

    def _ordered(self, op, a, b, last):
        """Whether signed numbers stand in order `op`: their high halves do, with the sign's bit turned, or are equal
        and the low ones stand in order `last`."""
        high = [self("xor", x[1], SIGN) for x in (a, b)]
        return self("or", self(op, *high), self("and", self("eq", a[1], b[1]), self(last, a[0], b[0])))

    def less(self, a, b):
        return self._ordered("lt", a, b, "lt")

    def at_least(self, a, b):
        return self._ordered("gt", a, b, "ge")

    def _shifted(self, x, n):
        """The magnitude `x` shifted `n` places to the right."""
        if n >= 32:
            return self("shr", x[1], n - 32), 0
        if n == 0:
            return x
        return self("or", self("shl", x[1], 32 - n), self("shr", x[0], n)), self("shr", x[1], n)

    def divide(self, x, divisor):
        """The quotient and the remainder of the magnitude `x`, two halves of at most 2^63, by the int `divisor`."""
        if divisor.bit_count() == 1:
            n = divisor.bit_length() - 1
            return self._shifted(x, n), (self("and", x[0], divisor - 1 & ONES), self("and", x[1], divisor - 1 >> 32))
        return self.long_divide(x, divisor)

    def long_divide(self, x, divisor):
        """What divide gives by 64 rounds, whatever the divisor."""
        by, less, rest = (divisor & ONES, divisor >> 32), -divisor & ONES, (0, 0)
        for _ in range(64):
            carried = self("shr", x[1], 31)
            x = self("shl", x[0], 1), self("or", self("shr", x[0], 31), self("shl", x[1], 1))
            rest = self("or", self("shl", rest[0], 1), carried), self(
                "or", self("shr", rest[0], 31), self("shl", rest[1], 1))
            same = self("and", self("eq", rest[1], by[1]), self("ge", rest[0], by[0]))
            fits = self("or", self("gt", rest[1], by[1]), same)
            high = self("sub", rest[1], by[1])
            left = self("add", rest[0], less), self.select(self("lt", rest[0], by[0]), self("add", high, ONES), high)
            rest, x = self.choose(fits, left, rest), self.choose(fits, self.add(x, (1, 0)), x)
        return x, rest

    def quotient(self, x, divisor, floor=True):
        """x / divisor of signed numbers, rounded down or, without `floor`, to zero."""
        minus = self.is_negative(x)
        q, _ = self.divide(self.choose(minus, self.negate(x), x), abs(divisor))
        turned = minus if divisor > 0 else self.opposite(minus)
        q = self.choose(turned, self.negate(q), q)
        if not floor:
            return q
        whole = self.multiply(q, halves(divisor))
        over = self("and", self("or", self("ne", whole[1], x[1]), self("ne", whole[0], x[0])), turned)
        return self.choose(over, self.add(q, (ONES, ONES)), q)

    def remainder(self, x, divisor, floor=True):
        """What x / divisor leaves, with the sign of the divisor or, without `floor`, of x."""
        minus = self.is_negative(x)
        _, r = self.divide(self.choose(minus, self.negate(x), x), abs(divisor))
        r = self.choose(minus, self.negate(r), r)
        if not floor:
            return r
        other = minus if divisor > 0 else self.opposite(minus)
        over = self("and", self("or", self("ne", r[0], 0), self("ne", r[1], 0)), other)
        return self.choose(over, self.add(r, halves(divisor)), r)


class Step(NamedTuple):
    """Step or operand `at` of the Rounds of a division: 0 and 1 are the halves divided, the steps follow."""
    at: int


class Rounds(NamedTuple):
    """The steps (op, *operands) of a division by rounds, an operand an int, a bool or a Step; and its results, the
    halves of the quotient and of the remainder, each an int or a Step."""
    steps: tuple
    results: tuple

    def needed(self, parts):
        """The places of the steps that the results `parts` are made of, in order."""
        left, seen = [self.results[i] for i in parts], set()
        while left:
            step = left.pop()
            if isinstance(step, Step) and step.at > 1 and step.at not in seen:
                seen.add(step.at)
                left += self.steps[step.at - 2][1:]
        return sorted(seen)


@functools.cache
def rounds(divisor, is_low):
    """The Rounds of a magnitude divided by `divisor`, of one whose high half is 0 where `is_low`."""
    steps = []

    def emit(*step):
        steps.append(step)
        return Step(len(steps) + 1)
    quotient, rest = Steps(emit).long_divide((Step(0), 0 if is_low else Step(1)), divisor)
    return Rounds(tuple(steps), (*quotient, *rest))


def write_out(made, part, values, emit):
    """Emit in order the steps of the Rounds `made` that its result `part` takes and `values`, {place: what was emitted},
    with the halves divided at 0 and 1, has not yet; that result."""
    take = lambda x: values[x.at] if isinstance(x, Step) else x
    for at in made.needed([part]):
        if at not in values:
            op, *operands = made.steps[at - 2]
            values[at] = emit(op, *map(take, operands))
    return take(made.results[part])


def halves(number):
    """The int `number` as (low, high)."""
    return number & ONES, number >> 32 & ONES
