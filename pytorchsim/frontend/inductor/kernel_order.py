"""The order XLA runs a graph's kernels in: its DefaultMemoryScheduler (xla/service/hlo_memory_scheduler.cc), the list
schedule, the depth-first one or the graph's own post-order, whichever has the lowest peak."""

import bisect
import collections
import itertools
import math
from typing import NamedTuple


class Step(NamedTuple):
    """A kernel, or an input of the graph, which makes nothing: the steps before it, {buffer it makes: bytes}, the
    buffers it uses, whether it makes a single element, those of the used whose place its result may take, those of
    the steps before it that it reads nothing of, and {buffer it makes: those that this one is computed from}."""
    before: tuple
    made: dict
    used: frozenset
    scalar: bool = False
    replaces: frozenset = frozenset()
    waits: frozenset = frozenset()
    reads: dict = {}


CONVERSIONS = {"float": {
    "signed": ("high",), "negative": ("signed",),
    "low negated": ("low",), "borrows": ("low negated",), "high + 1": ("high",),
    "high and borrow": ("borrows", "high + 1", "high"), "high negated": ("high and borrow",),
    "upper": ("negative", "high negated", "high"), "lower": ("negative", "low negated", "low"),
    "zeros": ("upper",), "shift": ("zeros",), "back": ("zeros",), "length": ("zeros",), "rest": ("shift",),
    "upper bits": ("upper", "rest"), "lower bits": ("lower", "shift"), "joined": ("upper bits", "lower bits"),
    "within upper": ("shift",), "upper alone": ("upper", "back"), "leading": ("within upper", "upper alone", "joined"),
    "mask": ("rest",), "lost": ("mask", "lower"), "any lost": ("lost",), "sticky": ("any lost",),
    "rounded": ("leading", "sticky"), "converted": ("rounded",), "converted bits": ("converted",),
    "exponent": ("shift",), "scaled": ("converted bits", "exponent"), "sign": ("negative",),
    "long bits": ("sign", "scaled"), "long": ("long bits",),
    "short": ("lower",), "short negated": ("short",), "short signed": ("negative", "short negated", "short"),
    "is short": ("length",), "float": ("is short", "short signed", "long"),
}, "index": {
    "sign of low": ("low",), "its negative": ("sign of low",), "is an int32": ("high", "its negative"),
    "sign of high": ("high",), "nearest int32": ("sign of high",),
    "within": ("is an int32", "low", "nearest int32"), "index": ("within",),
}, "moved": {
    "low sum": ("low",), "wraps": ("low sum", "low"), "high + 1": ("high",), "moved": ("wraps", "high + 1", "high"),
}}
"""XLA's steps, each with its operands, of a 64-bit number converted to fp32 (its leading 32 bits with a sticky one,
converted, the exponent and sign put back, or the number if short), to the s32 index a slice or an update starts at (the
nearest one, if it has no such value), and of its sum with a constant, the halves of which are "low sum" and "moved"."""


def _tile(n, least, most):
    """The elements a tile has on a side of `n`: `most`, or on a shorter one the next power of two, `least` at least."""
    return most if n > most else max(least, 1 << (n - 1).bit_length())


def tiled_bytes(sizes, strides, itemsize):
    """The bytes a v6e tensor takes: its last two dimensions fill tiles of 8 rows by 128 lanes, one alone of 1024, a
    shorter side the next power of two (the T(8,128), T(2,128), T(1024) and T(128) of its HLO layouts), but no fewer
    rows than fill a word of 32 bits in each lane."""
    return tiled_elements(sizes, strides, max(4 // itemsize, 1)) * itemsize


def tiled_elements(sizes, strides, word=1):
    """The elements tiled_bytes counts, `word` of them to a word of a lane."""
    dims = [n for _, n in sorted((stride, n) for n, stride in zip(sizes, strides) if n != 1)] or [1]
    return _up(dims[0], _tile(dims[0], 128 * word, 1024)) if len(sizes) == 1 else _in_tiles(dims, word)


def _up(n, tile):
    """`n` rounded up to a multiple of `tile`."""
    return -(-n // tile) * tile


def _in_tiles(dims, word):
    """The elements in the tiles of a tensor of `dims`, the innermost first."""
    rows = dims[1] if len(dims) > 1 else 1
    return _up(dims[0], 128) * _up(rows, _tile(rows, word, 8)) * math.prod(dims[2:])


def slice_bytes(sizes, strides, itemsize):
    """The bytes XLA counts of a slice: tiled_bytes', but a dimension it takes one index of stays one of its tiles', as in
    bf16[1024,128,32,1]{0,3,2,1:T(2,128)(2,1)}, the first elements of 32 pairs."""
    word = max(4 // itemsize, 1)
    return (_in_tiles([n for _, n in sorted(zip(strides, sizes))], word) if len(sizes) > 1
            else tiled_elements(sizes, strides, word)) * itemsize


def picked_bytes(rows, sizes, strides, at, itemsize):
    """The bytes XLA counts of a table whose dimension `at` an index picks `rows`, a list of sizes, of: the result's, in
    whole tiles, and where a tile holds several rows of the table one of 8 rows for each. None for picked elements."""
    order = [d for _, d in sorted((stride, d) for d, stride in enumerate(strides) if sizes[d] != 1)]
    place = order.index(at)
    if not place:
        return None
    result = [*(sizes[d] for d in order[:place]), *reversed(rows), *(sizes[d] for d in order[place + 1:])]
    return tiled_bytes(result, range(1, len(result) + 1), itemsize) * (8 if place == 1 else 1)


def element_bytes(sizes, itemsize):
    """The bytes XLA counts of a table of which an index picks, or writes, each element of a tensor of `sizes`: a tile
    of 8 by 128 for each, those that pad the tensor too."""
    return tiled_bytes(sizes, range(len(sizes), 0, -1), itemsize) * 1024


def least_bytes(sizes, word=1):
    """The elements that the tiles of a tensor of `sizes` hold in the order of its dimensions that needs the fewest, the
    size of XLA's own buffers: it lays pairs over the rows, not over the lanes. `word` as tiled_elements'."""
    dims = [n for n in sizes if n != 1]
    if len(dims) < 2:
        return tiled_elements(dims or [1], (1,), word)
    outer = lambda *inner: [n for d, n in enumerate(dims) if d not in inner]
    return min(tiled_elements([*outer(rows, lanes), dims[rows], dims[lanes]], range(len(dims), 0, -1), word)
               for rows, lanes in itertools.permutations(range(len(dims)), 2))


def keeps_rows(sizes):
    """Whether XLA lays a graph input of `sizes` out row by row: unless two other dimensions innermost take fewer bytes
    in whole tiles. Held against 1,247 parameters of v6e programs."""
    return tiled_elements(sizes, range(len(sizes), 0, -1)) == least_bytes(sizes)


def xla_order(steps, returned, more=0, free=None, readers=None):
    """The indices of `steps`, given in the graph's order, as XLA schedules them; `returned`: the buffers that live on,
    in the order the graph returns them; `more`: the instructions XLA's graph has beside the steps. XLA starts from its
    graph's post-order, where a value's users keep the order they were made in; of orders with the same peak it takes
    the first. An index past `steps` is that of one of a step's several results. `free`: None, or the steps that only
    repeat a tensor or count, and those the SparseCores compute, where there are some: XLA's latency-hiding scheduler
    goes over the order of such a program (_sink_free). `readers`: {buffer, or step that is an input: the steps that
    read it, in the order of its users in XLA}, None the graph's order."""
    makers = {name: i for i, step in enumerate(steps) for name in step.made}
    steps, makers = _with_results(_numbered(steps, makers, returned), makers, returned)
    steps = [*steps, Step(tuple(dict.fromkeys(makers[name] for name in returned if name in makers)), {}, frozenset())]
    needed = {j for step in steps for j in step.before}
    graph = _post_order(steps, [i for i in range(len(steps)) if i not in needed], lambda before: before)
    at, returned = {i: place for place, i in enumerate(graph)}, frozenset(returned)
    steps = [steps[i]._replace(before=tuple(at[j] for j in steps[i].before),
                               waits=frozenset(at[j] for j in steps[i].waits)) for i in graph]
    users = [[] for _ in steps]
    for i, step in enumerate(steps):
        for j in step.before:
            users[j].append(i)
    places = {at[makers.get(name, name)]: {at[i]: k for k, i in enumerate(dict.fromkeys(after))}
              for name, after in (readers or {}).items() if name in makers or name in at}
    users = [_as_listed(j, users, places.get(j, {}), graph) for j in range(len(steps))]
    inputs = [i for i, step in enumerate(steps) if not step.before and not step.made]
    first = [*sorted(inputs, key=lambda i: graph[i]), *(i for i in range(len(steps)) if i not in set(inputs))]
    orders = [_list_order(steps, users, returned, first), _depth_first_order(steps, users, more), range(len(steps))]
    order = min(orders, key=lambda order: _peak(steps, order, returned))
    order = order if free is None else _sink_free(steps, order, {at[i] for i in free})
    return [graph[i] for i in order if graph[i] != len(steps) - 1]


def _as_listed(j, users, places, graph):
    """The users of step `j` by `places`, {step: its place among them}: a step that is no kernel of the graph has that
    of what reads it, one without a place comes last, in the order of `graph`."""
    def place(i):
        while i not in places and users[i]:
            i = min(users[i], key=lambda k: graph[k])
        return places.get(i, len(places))

    return sorted(users[j], key=lambda i: (place(i), graph[i]))


def copies_for_a_loop(step):
    """Whether `step` is one of with_loops' copies, which XLA's later passes fuse into one or take out again."""
    return any(isinstance(name, tuple) and name[0] in ("held", "loop") for name in step.made)


def _sink_free(steps, order, free):
    """`order` with each of the steps `free`, which take the TPU's other cores no time, and XLA's get-tuple-elements and
    bitcasts, which make nothing of their own, right before the first that reads it, as XLA's latency-hiding scheduler
    puts it. A step that the SparseCores compute stands for the end of their program."""
    views = {j for step in steps for j in step.before if j in free or steps[j].before and not steps[j].made}
    out = {}

    def put(i):
        for j in steps[i].before:
            if j in views and j not in out:
                put(j)
        out[i] = None

    for i in order:
        if i not in views:
            put(i)
    return [*out]


def sink_fills(steps, order, fills):
    """`order` with each of the steps `fills`, which fill a tensor with a constant or repeat an input of the graph, right
    before the first that reads it, where XLA's later passes put it; one that no step reads stays where it is."""
    read = {i for step in steps for i in step.before}
    fills = [i for i in order if i in fills and i in read]
    out = [i for i in order if i not in fills]
    for i in fills:
        out.insert(next(k for k, j in enumerate(out) if j < len(steps) and i in steps[j].before), i)
    return out


def _numbered(steps, makers, returned):
    """`steps` with the results of each in the order XLA numbers them: the one that is first read last comes first.
    Those each computed from another result of a kernel of several are siblings by that kernel: ahead of the others, the
    one of them first read last in front and the rest in the order they are first read; one alone comes last."""
    steps = [*steps, Step(tuple(dict.fromkeys(makers[name] for name in returned if name in makers)), {},
                          frozenset(returned))]
    needed, first = {j for step in steps for j in step.before}, {}
    ends = [i for i in range(len(steps)) if i not in needed]
    for place, i in enumerate(_post_order(steps, ends, lambda before: before)):
        for name in steps[i].used:
            first.setdefault(name, place)
    several = {name for step in steps if len(step.made) > 1 for name in step.made}
    out = []
    for step in steps[:-1]:
        names = [*step.made]
        places = {name: i for i, name in enumerate(names)}
        names.sort(key=lambda name: (first.get(name, -1), places[name]), reverse=True)
        shared = collections.Counter(itertools.chain(*step.reads.values()))
        by_result = [name for name in names if any(shared[x] == 1 for x in several & step.reads.get(name, frozenset()))]
        others = [name for name in names if name not in by_result]
        names = by_result[:1] + by_result[:0:-1] + others if len(by_result) > 1 else others + by_result
        out.append(step._replace(made={name: step.made[name] for name in names}))
    return out


def _with_results(steps, makers, returned):
    """`steps` and, behind them, one for each result of a step that makes several (XLA's get-tuple-element), which uses
    no buffer and comes between its maker and what reads it; and `makers` {buffer: its step} with them. What reads the
    two halves of a 64-bit number waits at each half, in XLA a bitcast of its own: behind the first."""
    out, results, read = list(steps), {}, frozenset(returned).union(*(step.used for step in steps))
    for i, step in enumerate(steps):
        for name in [name for name in step.made if name in read and len(step.made) > 1]:
            results[name] = len(out)
            out.append(Step((i,), {}, frozenset()))
    for i, step in enumerate(steps):
        mine = results.keys() & step.used
        before = [[results[name] for name in steps[j].made if name in mine and j not in step.waits] or [j]
                  for j in step.before]
        before = [*itertools.chain(*before)]
        if any((name, "high") in mine for name in mine):
            before[1:] = sorted(before[1:], key=lambda j: j not in step.waits)
        out[i] = step._replace(before=tuple(before))
    return out, {**makers, **results}


def with_copies(steps, copies):
    """`steps` where each step that reads a graph input written in place reads its copy, as XLA's copy insertion leaves
    them; `copies`: {the input's step: (the copy's step, its buffer)}."""
    out = []
    for i, step in enumerate(steps):
        taken = [copies[j] for j in step.before if j in copies and copies[j][0] != i]
        before = tuple(dict.fromkeys(copies[j][0] if j in copies and copies[j][0] != i else j for j in step.before))
        out.append(step._replace(before=before, used=step.used.union(name for _, name in taken)))
    return out


def with_views(steps, views, turned=()):
    """`steps` where each plain copy or hand-written kernel of a view reads it through a step of its own, XLA's bitcast,
    which a copy, no fusion, cannot take in; those of the same view share it. `views`: {(the copy, the buffer it reads):
    (the step that makes it, the view's shape)}. What reads a copy of `turned` reads it through a bitcast too."""
    out, made = list(steps), {}
    for (i, name), (j, shape) in views.items():
        if j not in out[i].before:
            continue
        if (name, shape) not in made:
            made[name, shape] = len(out)
            out.append(Step((j,), {}, frozenset({name})))
        out[i] = out[i]._replace(before=tuple(made[name, shape] if k == j else k for k in out[i].before))
    for i in turned:
        out = [step._replace(before=tuple(len(out) if k == i else k for k in step.before)) for step in out]
        out.append(Step((i,), {}, frozenset(out[i].made)))
    return out


def with_shapes(steps, reads, computed):
    """`steps` where what is read in several shapes is read in each through a step of its own, XLA's bitcast, or as one
    more result of the kernel that makes it where that computes it in each, the buffers `computed`. `reads`: {(a step,
    the buffer it reads): (the step that makes it, the shapes, None for the buffer's own)}."""
    out, made = list(steps), {}
    for (i, name), (j, shapes) in reads.items():
        if j not in out[i].before:
            continue
        for shape in shapes:
            if (name, shape) not in made:
                made[name, shape] = j if shape is None or name in computed else len(out)
                if made[name, shape] != j:
                    out.append(Step((j,), {}, frozenset({name})))
                elif shape is not None:
                    out[j] = out[j]._replace(made={**out[j].made, (name, shape): out[j].made[name]})
        read = [made[name, shape] for shape in shapes]
        used = {(name, shape) if name in computed and shape is not None else name for shape in shapes}
        before = itertools.chain(*(read if k == j else [k] for k in out[i].before))
        out[i] = out[i]._replace(before=tuple(dict.fromkeys(before)), used=out[i].used - {name} | used)
    return out


def with_parts(steps, parts):
    """`steps` where each that reads a tensor and its first elements too reads those through a step of its own, XLA's
    bitcast of a slice that fills the same tiles. `parts`: {step: [(the step it reads, its buffer)]}."""
    out = list(steps)
    for i, read in parts.items():
        for j, name in read:
            before = list(out[i].before)
            before.insert(before.index(j) + 1, len(out))
            out.append(Step((j,), {}, frozenset({name})))
            out[i] = out[i]._replace(before=tuple(before))
    return out


def with_numbers(steps, numbers):
    """`steps`, and behind them XLA's on each 64-bit number alone; `numbers`: {(the step of its low 32 bits, of its
    high): {step that reads it: its uses}}, a use one of CONVERSIONS, "sum" (reads the carry), "reshaped" (reads the
    bitcast of each half) or "itself". What only converts it reads neither half."""
    out = list(steps)
    for (low, high), readers in numbers.items():
        (size,), uses = steps[high].made.values(), set().union(*readers.values())
        place = {"low": low, "high": high}
        names = {key: next(iter(steps[i].made)) for key, i in place.items()}
        for key, operands in itertools.chain(*(CONVERSIONS[use].items() for use in CONVERSIONS if use in uses)):
            if key not in place:
                place[key], names[key] = len(out), (key, names["high"])
                out.append(Step(tuple(place[x] for x in operands), {names[key]: size},
                                frozenset(names[x] for x in operands), True))
        bitcasts = {}
        for i in (high, low) if "reshaped" in uses else ():
            bitcasts[i] = len(out)
            out.append(Step((i,), {}, frozenset(steps[i].made)))
        for j, found in readers.items():
            before = list(out[j].before)
            converted = [x for use in CONVERSIONS if use in found for x in ("low sum", use)[use != "moved":]]
            used, at = out[j].used | {names[use] for use in converted}, min(map(before.index, (low, high)))
            if found <= CONVERSIONS.keys():
                before, used = [i for i in before if i not in (low, high)], used - {names["low"], names["high"]}
            if "sum" in found:
                place["carry"], names["carry"] = place.get("carry", len(out)), ("carry", names["high"])
                if place["carry"] == len(out):
                    out.append(Step((high,), {names["carry"]: size}, frozenset({names["high"]}), True))
                before.insert(before.index(high) + 1, place["carry"])
                used |= {names["carry"]}
            if "reshaped" in found:
                before = [bitcasts.get(i, i) for i in before]
            before[at:at] = [place[use] for use in converted]
            out[j] = out[j]._replace(before=tuple(before), used=used)
    return out


def with_scalars(steps, ops, readers):
    """`steps`, and behind them XLA's on single elements, which it fuses into nothing; `ops`: {name: (operands, bytes)},
    each behind the ops it reads, an operand an op's name or (step, buffer); `readers`: {step: (the operands it reads
    in place of the (step, buffer) that ops start from, those of them it no longer reads)}."""
    out, place = list(steps), {}
    taken = lambda operands: [(place[x], x) if x in ops else x for x in operands]
    for name, (operands, size) in ops.items():
        read = taken(operands)
        place[name] = len(out)
        before = tuple(dict.fromkeys(i for i, _ in read))
        out.append(Step(before, {name: size}, frozenset(x for _, x in read), True))
    for j, (operands, dropped) in readers.items():
        read, before = taken(operands), list(out[j].before)
        used = out[j].used - {x for _, x in dropped} | {x for _, x in read}
        gone = {i for i, _ in dropped if not used & out[i].made.keys()} - {i for i, _ in read}
        at = min((before.index(i) for i, _ in dropped if i in before), default=len(before))
        before[at:at] = [i for i, _ in read]
        out[j] = out[j]._replace(before=tuple(dict.fromkeys(i for i in before if i not in gone)), used=used)
    return out


def with_halves(steps, highs):
    """`steps` with a buffer of `highs`, {the high half of a 64-bit number: its low one}, named as that of one that one
    buffer holds."""
    named = {high: (low, "high") for high, low in highs.items()}
    return [step._replace(made={named.get(name, name): size for name, size in step.made.items()},
                          used=frozenset(named.get(name, name) for name in step.used),
                          replaces=frozenset(named.get(name, name) for name in step.replaces)) for step in steps]


def with_loops(steps, loops):
    """`steps` as XLA's pass for gather loops leaves them; `loops`: {step: (what it takes in parts, each (its maker's
    step, buffer, bytes), the steps of the copies it holds)}, and visits them behind all the loop reads. XLA copies what
    is held once more before and behind it, which alone waits for the loop ahead; what leads to a later loop alone waits
    for what else its reader reads, unless something before it already waits. A step of no bytes only names where a
    kernel writes, and is none of XLA's."""
    ahead = set(loops)
    for i in reversed(range(len(steps))):
        if i in ahead:
            ahead.update(steps[i].before)
    behind, read, led, waits = set(loops), set(), [], {}
    for i, step in enumerate(steps):
        led.append(frozenset(step.before).union(*(led[j] for j in step.before)))
        late = [j for j in step.before if j in behind]
        if late:
            behind.add(i)
        for k in late if i in ahead else ():
            apart = frozenset().union(*(led[j] | {j} for j in step.before if j not in behind)) - led[k] - read
            apart = {j for j in apart if any(steps[j].made.values()) or steps[j].before}
            for j in apart:
                if apart.isdisjoint(steps[j].before) and led[j].isdisjoint(waits):
                    waits.setdefault(j, []).append(k)
            read |= apart
    out = [step._replace(before=(*step.before, *waits.get(i, ())), waits=frozenset(waits.get(i, ())) - {*step.before})
           for i, step in enumerate(steps)]
    for i, (taken, held) in loops.items():
        places = range(len(out), len(out) + len(taken))
        out += [Step((j,), {("loop", i, name): n}, frozenset({name})) for j, name, n in taken]
        used = out[i].used | {name for j in places for name in out[j].made}
        copies = {}
        for j in held:
            (name, n), = steps[j].made.items()
            copies[j] = len(out)
            out.append(Step((j,), {("loop", i, name): n}, frozenset({name})))
            used = used - {name} | out[-1].made.keys()
        before = dict.fromkeys((*out[i].before, *held))
        out[i] = out[i]._replace(before=(*(copies.get(j, j) for j in before), *places), used=used)
    for j in dict.fromkeys(j for _, held in loops.values() for j in held):
        out.append(Step(steps[j].before, {("held", j): sum(steps[j].made.values())}, steps[j].used))
        out[j] = out[j]._replace(before=(len(out) - 1, *waits.get(j, ())), used=frozenset(out[-1].made))
    return out


def _uses(steps, returned):
    """{buffer: the uses to come}, one more for a returned one."""
    left = {name: int(name in returned) for step in steps for name in step.made}
    for step in steps:
        for name in step.used & left.keys():
            left[name] += 1
    return left


def _list_order(steps, users, returned, first):
    """XLA's ListScheduler: of the steps that are ready the one that frees the most bytes less those it makes, then the
    one with the most users, then the last to have got ready or that priority; one of a single element first. A step
    that is one of a kernel's several results uses them all, as XLA counts a get-tuple-element."""
    size = {name: n for step in steps for name, n in step.made.items()}
    of = [steps[step.before[0]].made if step.before and not step.made and not step.used else () for step in steps]
    steps = [step._replace(used=frozenset(made)) if len(made) > 1 else step for step, made in zip(steps, of)]
    left, waits = _uses(steps, returned), [len(step.before) for step in steps]
    ready, at, order, stamps = [], {}, [], itertools.count()

    def priority(i):
        step = steps[i]
        if step.scalar:
            return math.inf, math.inf
        index = 8 * len(step.made) if len(step.made) > 1 else 0
        freed = sum(size[name] for name in step.used if left.get(name) == 1)
        return freed - sum(step.made.values()) - index, len(users[i])

    def add(i):
        at[i] = (priority(i), next(stamps), i)
        bisect.insort(ready, at[i])

    for i in first:
        if not waits[i]:
            add(i)
    while ready:
        i = ready.pop()[-1]
        del at[i]
        order.append(i)
        for name in steps[i].used & left.keys():
            left[name] -= 1
        for j in users[i]:
            waits[j] -= 1
            if not waits[j]:
                add(j)
        last = {name for name in steps[i].used if left.get(name) == 1}
        near = dict.fromkeys(k for j in steps[i].before if j not in steps[i].waits for k in users[j]) if last else ()
        for j in near:
            if j in at and priority(j) != at[j][0]:
                ready.remove(at[j])
                add(j)
    return order


def _depth_first_order(steps, users, more=0):
    """XLA's DFSMemoryScheduler: each step after those before it, of which the one with the most users to spare on its
    way comes first, then the one with the most bytes on its way, then the last; an input counts for neither, nor does a
    step that is only waited for. Both sums are held to what the graph has: its instructions, `more` than the steps, and
    the bytes up to there."""
    spare, size = [0] * len(steps), [0] * len(steps)
    total, operands = 0, [[j for j in step.before if j not in step.waits] for step in steps]
    readers = collections.Counter(itertools.chain(*operands))
    for i in range(len(steps)):
        if not (steps[i].made or steps[i].before):
            continue
        made = sum(steps[i].made.values())
        total += made
        spare[i] = min(max(readers[i] - 1, 0) + sum(spare[j] for j in operands[i]), len(steps) + more)
        size[i] = min(made + sum(size[j] for j in operands[i]), total)
    first = lambda before: sorted(before, key=lambda j: (-spare[j], -size[j], -j))
    return _post_order(steps, [i for i in range(len(steps)) if not users[i]], first)


def _post_order(steps, roots, sort):
    """The steps `roots` lead back to, each after those before it, which `sort` puts in the order to visit."""
    done, order = set(), []
    for root in roots:
        stack = [(root, False)]
        while stack:
            i, left = stack.pop()
            if left:
                order.append(i)
            elif i not in done:
                done.add(i)
                stack.append((i, True))
                stack += [(j, False) for j in reversed(sort(steps[i].before)) if j not in done]
    return order


def _peak(steps, order, returned):
    """The most bytes alive at once; a result takes the place of an operand no step needs after it, where it may and its
    step reads the operand from the step that makes it: not one of several results, nor through a view."""
    size = {name: n for step in steps for name, n in step.made.items()}
    maker = {name: i for i, step in enumerate(steps) for name in step.made}
    left, now, peak = _uses(steps, returned), 0, 0
    for i in order:
        step = steps[i]
        now += sum(step.made.values())
        peak = max(peak, now - max((size[name] for name in step.replaces
                                    if left.get(name) == 1 and maker[name] in step.before), default=0))
        for name in step.used & left.keys():
            left[name] -= 1
        now -= sum(size[name] for name in (step.used | step.made.keys()) & left.keys() if left[name] == 0)
    return peak
