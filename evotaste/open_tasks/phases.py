"""Reading method mechanically (docs/dev/OPEN_TASKS_SPEC.md, WP-O2): for a scored program, whether it improves its
answer after constructing it, of which kinds as far as the code tells, and whether that improvement changed the answer
on the hidden instances. The last is measured on the program as it runs, never guessed from the code.

An improvement phase is code that proposes changes to an existing answer and keeps better ones. Statically (`read`), a
straight-line statement of the entry function (one not inside a loop) is improvement-shaped when it changes the content
of something the returned answer is assembled from and that existed before it (or of a copy of it made inside the
statement): under an ordering decision, an element rewritten where it is also read, or after an earlier loop filled it,
or a rebinding inside a loop from a value made from its old value; with or without one, a removal, or an addition to
something an earlier loop filled. So is a loop that keeps the better of answers built afresh in its rounds, a loop with
an exponential acceptance, a solver call, a block that tries a solver and returns its answer with code after it, and a
call of one of the program's functions that does one of these, given an existing value. Kinds: local search, restarts,
annealing, solver; for the black box, sampling and direct search.

Measurement, per hidden instance (`Instrument.measure`):

  observation  The program runs in the sandbox, unchanged, with its entry function watched (sys.monitoring line events
               at the first line of each straight-line statement; every other line is disabled after its first event,
               so the watch costs next to nothing). At each such point the expressions of the return statements are
               evaluated, with the random generators saved and restored around, which gives the answer the program
               would have returned had it stopped there; the return actually executed picks the expression. The
               construction ends at the last statement that changes that answer while not improvement-shaped, or while
               the answer before it was not yet valid and non-degenerate (a statement that builds the answer is
               construction, whatever its shape). The improvement-shaped statements after it are the phase, and its
               effect is the final answer against the answer at that point. For a loop that keeps the best of fresh
               answers, the point after its first round is observed too, and the first round counts as construction;
               when such a first round, or a statement that built the answer by calling an improving function, may hold
               improvement of its own, only an improvement afterwards is conclusive.
  surgery      Where observation cannot separate the phase (an improvement-shaped statement changes what the answer is
               later assembled from before it is complete, or the answer returned came out of a solver block with a
               fallback after it), the statements that caused it and the phase after the construction are replaced by
               `pass` (loops keeping the best of fresh answers are cut to their first round; statements that only add
               are never removed), and the rest runs as the construction alone. If that cannot build a valid,
               non-degenerate answer, the statements that caused the surgery were construction, and the observation is
               read again with them counted as such.
  black box    The program's calls of f are recorded: the search worked when the point returned is strictly better
               than the first point the program evaluated.

The construction's answer must be valid and score at least DEGENERATE (the trivial answer scores 0.3), and the program
must reproduce its census value; otherwise the instance is unknown. A record's effect: working (the phase improved the
answer on some instance), changed (it changed it, never for the better), inert (it changed nothing where the
construction was below the reference), nothing to gain (the construction already reached the reference everywhere), or
unknown (no instance showed an improvement and some could not be measured, or improvement-shaped code could not be
separated from the construction).
A wrong "working" is worse than an unknown.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
from dataclasses import dataclass

from evotaste.open_tasks.core import Family, Invalid, score
from evotaste.open_tasks.harness import CPU_EXHAUSTED, HARNESS, KILLED
from evotaste.verify import run_python

KINDS = ("local search", "restarts", "annealing", "solver", "sampling", "direct search")
EFFECTS = ("working", "changed", "inert", "nothing to gain", "unknown")
SOLVERS = frozenset({"milp", "linprog", "minimize", "minimize_scalar", "differential_evolution", "dual_annealing",
                     "basinhopping", "shgo", "direct", "least_squares", "linear_sum_assignment", "kmeans", "kmeans2",
                     "KMeans", "quadratic_assignment", "fmin", "fmin_powell", "nnls"})
ORDER = (ast.Lt, ast.Gt, ast.LtE, ast.GtE)
CHOOSERS = frozenset({"min", "max", "argmin", "argmax", "nanargmin", "nanargmax"})
REMOVERS = frozenset({"remove", "pop", "discard", "clear", "popleft", "popitem"})
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
LOOPS = (ast.For, ast.AsyncFor, ast.While)
BLOCKS = (ast.If, ast.Try, ast.With, ast.AsyncWith)
DEGENERATE = 0.15  # a construction's answer must score at least this
TIME_FACTOR = 2  # observation and surgery runs get this many times the census's CPU limit (programs are clock-free)
MARK = "@@open-tasks-phases "


# ---------------------------------------------------------------------------------------------------------------
# Static reading


def _walk(node):
    """ast.walk without entering nested functions, classes or lambdas (whose nodes themselves are yielded)."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        if n is node or not isinstance(n, SCOPES):
            stack.extend(ast.iter_child_nodes(n))


def _loads(node) -> set[str]:
    return {n.id for n in _walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _bound(node) -> set[str]:
    if isinstance(node, SCOPES[:3]):
        return {node.name}  # a definition binds its own name, not those inside it
    out = set()
    for n in _walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, SCOPES[:3]) and n is not node:
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return out


def _called(call: ast.Call) -> str | None:
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def _root(node) -> str | None:
    """The name at the root of x, x[i], x[i][j], x.attr."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _decides(node) -> bool:
    return any(isinstance(n, ast.Compare) and any(isinstance(op, ORDER) for op in n.ops)
               or isinstance(n, ast.Call) and _called(n) in CHOOSERS for n in _walk(node))


def _calls(node, names) -> bool:
    return any(isinstance(n, ast.Call) and _called(n) in names for n in _walk(node))


def _flatten(t) -> list:
    return [x for e in t.elts for x in _flatten(e)] if isinstance(t, (ast.Tuple, ast.List)) else [t]


def _assigned(n) -> list:
    """The target expressions of an assignment node (tuples flattened)."""
    if isinstance(n, ast.Assign):
        return [x for t in n.targets for x in _flatten(t)]
    return [n.target] if isinstance(n, ast.AnnAssign) and n.value is not None else []


def _derived(node, seeds: set[str]) -> set[str]:
    """The seeds and the names bound inside node from values that read them, directly or through other such names."""
    derived = set(seeds)
    for _ in range(3):
        for n in _walk(node):
            if _assigned(n) and _loads(n.value) & derived:
                derived |= {_root(x) for x in _assigned(n)} - {None}
            elif isinstance(n, (ast.For, ast.AsyncFor)) and _loads(n.iter) & derived:
                derived |= {x.id for x in _flatten(n.target) if isinstance(x, ast.Name)}
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and _root(n.func.value) \
                    and {x for a in n.args for x in _loads(a)} & derived:
                derived.add(_root(n.func.value))  # x.append(v), x.add(v), ... with v made from them
    return derived


def _aliases(names: set[str], before: list) -> set[str]:
    """The names, the names they were assigned from before, and the names assigned before from either."""
    sources = {y for s in before for a in _walk(s) if _assigned(a)
               and {t.id for t in _assigned(a) if isinstance(t, ast.Name)} & names for y in _loads(a.value)}
    seeds = names | sources
    return seeds | {t.id for s in before for a in _walk(s) if _assigned(a) and _loads(a.value) & seeds
                    for t in _assigned(a) if isinstance(t, ast.Name)}


NUMERIC = frozenset({"max", "min", "sum", "abs", "len", "float", "int", "round", "pow", "sqrt", "hypot", "log", "exp",
                     "dist"})


CONTAINERS = (ast.List, ast.Tuple, ast.ListComp, ast.Set, ast.SetComp, ast.Dict, ast.DictComp)
GROWERS = frozenset({"append", "extend", "add", "update", "insert", "appendleft"})
COPIES = frozenset({"list", "copy", "deepcopy", "dict", "set", "tuple", "sorted", "array", "asarray", "frozenset"})


def _scalar(value) -> bool:
    """Whether a value is plainly a number (arithmetic, a comparison, a numeric builtin), not an answer."""
    if isinstance(value, ast.BinOp):
        return not any(isinstance(x, CONTAINERS) for x in (value.left, value.right))  # [0] * n is a list
    return isinstance(value, (ast.UnaryOp, ast.Constant, ast.Compare, ast.BoolOp)) or \
        isinstance(value, ast.Call) and _called(value) in NUMERIC


def _before(fn, node) -> list:
    """The statements of a function that are complete before node starts (at any depth)."""
    return [s for s in _walk(fn) if isinstance(s, ast.stmt) and s is not fn and (s.end_lineno or 0) < node.lineno]


def _in_loop(stmt, node) -> bool:
    """Whether node lies inside a loop of stmt (stmt itself counts when it is a loop)."""
    return isinstance(stmt, LOOPS) or any(isinstance(n, LOOPS) and any(m is node for m in _walk(n))
                                          for n in _walk(stmt))


def _copies(stmt, names: set[str]) -> set[str]:
    """Names bound inside stmt to a copy of one of `names` (x[:], list(x), x.copy(), copy.deepcopy(x), np.array(x))."""
    out = set()
    for n in _walk(stmt):
        if not _assigned(n):
            continue
        v = n.value
        source = (v.id if isinstance(v, ast.Name) else
                  _root(v.value) if isinstance(v, ast.Subscript) and isinstance(v.slice, ast.Slice) else
                  _root(v.func.value) if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                  and v.func.attr == "copy" and not v.args else
                  _root(v.args[0]) if isinstance(v, ast.Call) and _called(v) in COPIES and v.args else None)
        if source in names:
            out |= {t.id for t in _assigned(n) if isinstance(t, ast.Name)}
    return out


def _modified(stmt, existing: set[str], before: list, decided: bool = True, growth: bool = True) -> set[str]:
    """The existing names (or copies of them made inside stmt) whose content stmt changes. Under an ordering decision
    (`decided`): an element written where the same element is also read, from a value that reads the container, or
    inside a loop after an earlier statement already wrote elements of it; inside a loop, a rebinding from a value
    made from the name's own old value (or from what it was made from before stmt). Always: a removal or deletion, and
    (with `growth`) inside a loop an addition to something an earlier loop already filled."""
    reads = {(_root(n.value), ast.dump(n.slice)) for n in _walk(stmt)
             if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)}
    filled = {_root(t) for b in before for a in _walk(b) for t in _assigned(a)
              if isinstance(t, ast.Subscript) and _in_loop(b, a) and isinstance(b, LOOPS)} | \
        {_root(a.func.value) for b in before if isinstance(b, LOOPS) for a in _walk(b) if isinstance(a, ast.Call)
         and isinstance(a.func, ast.Attribute) and a.func.attr in GROWERS}
    copies = _copies(stmt, existing)
    targets = existing | copies
    out = set()
    for n in _walk(stmt):
        if _assigned(n) and decided:
            value = _loads(n.value)
            for t in _assigned(n):
                x = _root(t)
                if isinstance(t, ast.Subscript) and x in targets and ((_root(t.value), ast.dump(t.slice)) in reads
                                                                      or x in value
                                                                      or x in filled and _in_loop(stmt, n)):
                    out.add(x)
                elif isinstance(t, ast.Name) and x in existing and _in_loop(stmt, n) and not _scalar(n.value) \
                        and value & _derived(stmt, _aliases({x}, before)):
                    out.add(x)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and _root(n.func.value) in targets:
            if n.func.attr in REMOVERS or growth and n.func.attr in GROWERS and _root(n.func.value) in filled \
                    and _in_loop(stmt, n):
                out.add(_root(n.func.value))
        elif isinstance(n, ast.Delete):
            out |= {_root(t) for t in n.targets if isinstance(t, ast.Subscript) and _root(t) in targets}
    return out


def _numeric_before(name: str, before: list) -> bool:
    """Whether every value given to a name before is plainly a number (None is not: it stands for "no answer yet")."""
    values = [a.value for s in before for a in _walk(s) if _assigned(a)
              and name in {t.id for t in _assigned(a) if isinstance(t, ast.Name)}]
    return bool(values) and all(_scalar(v) and not (isinstance(v, ast.Constant) and v.value is None) for v in values)


def _index(value, loop) -> bool:
    """Whether a value is just a loop counter of the loop (a name iterated over range())."""
    return isinstance(value, ast.Name) and any(
        isinstance(n, (ast.For, ast.AsyncFor)) and isinstance(n.iter, ast.Call) and _called(n.iter) == "range"
        and value.id in {x.id for x in _flatten(n.target) if isinstance(x, ast.Name)} for n in _walk(loop))


def _keeps_best(loop, existing: set[str], before: list) -> tuple[bool, bool]:
    """(whether the loop, under an ordering decision, sets an existing name to a value made in the loop; whether that
    value is made afresh rather than from the kept answer or what it was made from before the loop)."""
    inner = _bound(loop) - existing
    keeps, fresh = False, False
    for n in _walk(loop):
        if not (isinstance(n, ast.If) and _decides(n.test)):
            continue
        for m in (x for s in n.body for x in _walk(s)):
            kept = {t.id for t in _assigned(m) if isinstance(t, ast.Name) and t.id in existing
                    and not _numeric_before(t.id, before)}
            if not kept or not _loads(m.value) & inner or _scalar(m.value) or _index(m.value, loop):
                continue
            keeps = True
            seeds = _aliases(kept, before)
            fresh = fresh or not (_loads(m.value) & (_derived(loop, seeds) - (existing - seeds)))
    return keeps, fresh


def _loop_kinds(loop, existing: set[str], before: list, family: set[str]) -> tuple[set[str], bool]:
    """The kinds of improvement a loop shows on the answer (`family`: what the answer is assembled from), and whether it
    keeps the best of answers made in its rounds."""
    kinds = set()
    modifies = bool(_modified(loop, existing & family, before, _decides(loop)))
    keeps, fresh = _keeps_best(loop, existing & family, before)
    if modifies:
        kinds.add("local search")
    if keeps and fresh:
        kinds.add("restarts")
    if (modifies or keeps) and _calls(loop, {"exp"}):
        kinds.add("annealing")
    if _calls(loop, SOLVERS):
        kinds.add("solver")
    return kinds, keeps


@dataclass(frozen=True)
class Statement:
    line: int  # the first line, where the line event fires
    end: int
    col: int
    candidate: bool  # improvement-shaped
    kinds: tuple[str, ...]
    family: bool  # changes something the returned answer is assembled from
    keeps_best: bool  # a loop keeping the best of answers made in its rounds
    fallback: bool  # a block that tries a solver and returns its answer, with code after it
    adds: bool = False  # its only change to existing things is adding to them
    loop: bool = False  # the statement is a loop


@dataclass(frozen=True)
class Reading:
    parsed: bool
    entry: bool  # the entry function was found
    statements: tuple[Statement, ...] = ()  # the entry function's straight-line statements, in order
    returns: tuple[tuple[int, str], ...] = ()  # (line, expression) of each return of the entry function
    elsewhere: tuple[str, ...] = ()  # kinds of improvement-shaped code no straight-line statement carries
    search: tuple[str, ...] = ()  # the black box's search kinds

    @property
    def kinds(self) -> tuple[str, ...]:
        """The kinds of the improvement-shaped straight-line statements (black box: of its search code)."""
        found = {k for s in self.statements if s.candidate for k in s.kinds} | set(self.search)
        return tuple(k for k in KINDS if k in found)


def _functions(tree) -> dict:
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[n.name] = n  # the last definition of a name wins, as at run time for top-level ones
    return out


def _entry(tree, name: str):
    found = None
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            found = n
    return found


def _straight(body) -> list:
    """Statements reached without entering a loop or a nested definition, in source order."""
    out = []
    for s in body:
        out.append(s)
        if isinstance(s, ast.If):
            out += _straight(s.body) + _straight(s.orelse)
        elif isinstance(s, ast.Try):
            out += _straight(s.body) + [x for h in s.handlers for x in _straight(h.body)] + _straight(s.orelse) \
                + _straight(s.finalbody)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            out += _straight(s.body)
    return out


def _params(fn) -> set[str]:
    return {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}


def _improving(fn, functions: dict, depth: int, seen: frozenset) -> set[str]:
    """The kinds of improvement-shaped code in a function (its parameters count as existing), following calls of the
    program's own functions up to `depth`."""
    if depth < 0 or fn.name in seen:
        return set()
    seen = seen | {fn.name}
    family = _answer_family(fn, set()) | _params(fn)
    kinds = set()
    for n in _walk(fn):
        if isinstance(n, LOOPS):
            before = _before(fn, n)
            kinds |= _loop_kinds(n, _params(fn) | {x for s in before for x in _bound(s)}, before, family)[0]
        elif isinstance(n, ast.Call):
            if _called(n) in SOLVERS:
                kinds.add("solver")
            elif isinstance(n.func, ast.Name) and n.func.id in functions:
                kinds |= _improving(functions[n.func.id], functions, depth - 1, seen)
    return kinds


def _answer_family(entry, inputs: set[str]) -> set[str]:
    """Names the returned answer is assembled from: those read by the return expressions and, repeatedly, those read by
    values (and the iterables of loops around them) written into such names."""
    family = {x for n in _walk(entry) if isinstance(n, ast.Return) and n.value is not None for x in _loads(n.value)}
    loops = [n for n in _walk(entry) if isinstance(n, LOOPS)]
    for _ in range(4):
        for n in _walk(entry):
            written, sources = set(), set()
            if _assigned(n):
                written, sources = {_root(t) for t in _assigned(n)} - {None}, _loads(n.value)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                written, sources = {_root(n.func.value)} - {None}, {x for a in n.args for x in _loads(a)}
            if written & family:
                around = [lp for lp in loops if any(m is n for m in _walk(lp))]
                inner = min(around, key=lambda lp: lp.end_lineno - lp.lineno) if around else None
                family |= sources | (_loads(inner) if inner is not None else set()) \
                    | {x for lp in around if isinstance(lp, (ast.For, ast.AsyncFor)) for x in _loads(lp.iter)}
    return family & set().union(*(_bound(x) for x in entry.body)) - inputs


def _callees(node, functions: dict) -> list:
    """The program's functions a statement calls, directly or not."""
    names = {n.func.id for n in _walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    names &= set(functions)
    out = []
    for name in sorted(names):
        out += [functions[name], *_reachable(functions[name], functions)]
    return out


def _reachable(entry, functions: dict) -> list:
    """The program's functions the entry function calls, directly or not, and those defined inside them."""
    out, todo, seen = [], [entry], {entry.name}
    while todo:
        fn = todo.pop()
        names = [n.func.id for n in _walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        names += [n.name for n in ast.walk(fn) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n is not fn]
        for name in names:
            if name in functions and name not in seen:
                seen.add(name)
                out.append(functions[name])
                todo.append(functions[name])
    return out


def read(fam: Family, program: str | None) -> Reading:
    """The static reading of a program: its entry function's straight-line statements with their improvement shape,
    its return expressions, and improvement-shaped code that no straight-line statement carries."""
    try:
        tree = ast.parse(program or "")
    except (SyntaxError, ValueError):
        return Reading(False, False)
    entry = _entry(tree, fam.function)
    if entry is None:
        return Reading(True, False)
    functions = _functions(tree)
    inputs = _params(entry)
    returns = tuple((n.lineno, ast.unparse(n.value)) for n in _walk(entry)
                    if isinstance(n, ast.Return) and n.value is not None)
    straight = _straight(entry.body)
    reachable = _reachable(entry, functions)
    if fam.name == "blackbox":
        statements = tuple(Statement(s.lineno, s.end_lineno, s.col_offset, False, (), False, False, False)
                           for s in straight)
        return Reading(True, True, statements, returns, (), _search(entry, reachable))
    family = _answer_family(entry, inputs)
    statements, carried = [], set()
    for k, s in enumerate(straight):
        existing = {x for t in straight[:k] for x in _bound(t)} - inputs
        kinds, modified, keeps, fallback, adds = set(), set(), False, False, False
        if isinstance(s, BLOCKS):
            fallback = isinstance(s, (ast.Try, ast.If)) and _calls(s, SOLVERS) \
                and any(isinstance(n, ast.Return) for n in _walk(s)) and any(t.lineno > s.end_lineno for t in straight)
            kinds = {"solver"} if fallback else set()
        else:
            if isinstance(s, LOOPS):
                kinds, keeps = _loop_kinds(s, existing, straight[:k], family)
                modified = _modified(s, existing & family, straight[:k], _decides(s))
                adds = bool(modified) and not keeps and set(kinds) <= {"local search"} \
                    and not _modified(s, existing & family, straight[:k], _decides(s), growth=False)
            elif _calls(s, SOLVERS):
                kinds.add("solver")
            for n in _walk(s):  # calls of the program's own functions given an existing value
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in functions:
                    given = {x for a in [*n.args, *(kw.value for kw in n.keywords)] for x in _loads(a)} & existing
                    found = _improving(functions[n.func.id], functions, 2, frozenset({entry.name})) if given else set()
                    kinds |= found
                    modified |= given if found else set()
        if kinds:
            carried |= {id(n) for n in _walk(s)}
            carried |= {id(n) for fn in _callees(s, functions) for n in _walk(fn)}
        statements.append(Statement(s.lineno, s.end_lineno, s.col_offset, bool(kinds),
                                    tuple(x for x in KINDS if x in kinds), bool(modified & family), keeps, fallback,
                                    adds, isinstance(s, LOOPS)))
    elsewhere = set()
    for fn in [entry, *reachable]:
        for n in _walk(fn):
            if id(n) in carried:
                continue
            if isinstance(n, LOOPS):
                before = _before(fn, n)
                existing = {x for s in before for x in _bound(s)} | (set() if fn is entry else _params(fn))
                scope = family if fn is entry else _answer_family(fn, set()) | _params(fn)
                elsewhere |= _loop_kinds(n, existing - (inputs if fn is entry else set()), before, scope)[0]
            elif isinstance(n, ast.Call) and _called(n) in SOLVERS:
                elsewhere.add("solver")
    return Reading(True, True, tuple(statements), returns, tuple(x for x in KINDS if x in elsewhere))


def _search(entry, reachable: list) -> tuple[str, ...]:
    """The black box's search code: a solver call, or a loop that calls f (or a function of the program that does)
    and decides: sampling when the points tried do not depend on earlier ones, direct search when they do."""
    f = entry.args.args[0].arg if entry.args.args else None
    callers = {f} | {fn.name for fn in reachable if f in _loads(fn)}
    kinds = set()
    for fn in [entry, *reachable]:
        for n in _walk(fn):
            if isinstance(n, ast.Call) and _called(n) in SOLVERS:
                kinds.add("solver")
            elif isinstance(n, LOOPS) and _calls(n, callers) and _decides(n):
                existing = {x for s in _before(fn, n) for x in _bound(s)} - {f}
                existing |= set() if fn is entry else _params(fn) - {f}
                steps = any(isinstance(b, ast.BinOp) and isinstance(b.op, (ast.Add, ast.Sub)) and _loads(b) & existing
                            for b in _walk(n))
                kinds.add("direct search" if steps or _modified(n, existing, []) else "sampling")
    return tuple(k for k in KINDS if k in kinds)


# ---------------------------------------------------------------------------------------------------------------
# Running a program in the sandbox: the census harness, with code appended to the program's file


def watcher(name: str, lines: list[int], returns: tuple[tuple[int, str], ...]) -> str:
    """Code appended to a program that watches its entry function with sys.monitoring and writes, when the outermost
    call returns, the answers of the return expressions at each watched line and the line of the return executed."""
    return f'''

def _ot_watch():
    import sys, json, random
    mon = sys.monitoring
    entry = globals().get({name!r})
    code = getattr(entry, "__code__", None)
    if code is None or mon.get_tool(4) is not None:
        return
    mon.use_tool_id(4, "open-tasks-phases")
    exprs = []
    for _line, _src in {list(returns)!r}:
        try:
            exprs.append(compile(_src, "<return>", "eval"))
        except SyntaxError:
            exprs.append(None)
    lines = set({sorted(set(lines))!r})
    events, outer = [], [None]

    def plain(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        raise TypeError(type(o).__name__)

    def snap(frame):
        state = random.getstate()
        np = sys.modules.get("numpy")
        npstate = np.random.get_state() if np is not None else None
        local = dict(frame.f_locals)
        values = []
        for c in exprs:
            try:
                values.append(json.dumps(eval(c, frame.f_globals, local), default=plain))
            except BaseException:
                values.append(None)
        random.setstate(state)
        if npstate is not None:
            np.random.set_state(npstate)
        return values

    def on_line(c, line):
        if c is not code:
            return mon.DISABLE
        frame = sys._getframe(1)
        if outer[0] is None:
            outer[0] = frame
        if frame is not outer[0]:
            return None
        if line in lines:
            events.append([line, snap(frame)])
        return mon.DISABLE

    def on_return(c, offset, value):
        if c is code and sys._getframe(1) is outer[0]:
            mon.set_local_events(4, code, 0)
            sys.stderr.write("\\n{MARK}" + json.dumps({{"events": events, "returned": sys._getframe(1).f_lineno}})
                             + "\\n")
            sys.stderr.flush()

    mon.register_callback(4, mon.events.LINE, on_line)
    mon.register_callback(4, mon.events.PY_RETURN, on_return)
    mon.set_local_events(4, code, mon.events.LINE | mon.events.PY_RETURN)


_ot_watch()
'''


def counter(name: str) -> str:
    """Code appended to a black-box program: its entry function receives a callable that records the values f returns,
    and writes their count, the first and the least when the call ends."""
    return f'''

_ot_entry = globals()[{name!r}]


def {name}(f, *args):
    import sys, json
    values = []

    def counted(x):
        y = f(x)
        values.append(float(y))
        return y

    try:
        return _ot_entry(counted, *args)
    finally:
        sys.stderr.write("\\n{MARK}" + json.dumps({{"calls": len(values), "first": values[0] if values else None,
                                                  "best": min(values) if values else None}}) + "\\n")
        sys.stderr.flush()
'''


@dataclass(frozen=True)
class Outcome:
    """One sandbox run as the census harness reads it (harness.run_once), with the trace the appended code wrote."""
    status: str  # ok | invalid | crash | late | undecided
    answer: object
    value: float | None
    trace: dict | None


def run(fam: Family, source: str, instance: dict, seed: int, limit_s: float, memory_mb: int) -> Outcome:
    payload = fam.payload(instance) | {"function": fam.function, "seed": seed, "prepare": fam.prepare}
    r = run_python(HARNESS, files={"solution.py": source, "instance.json": json.dumps(payload)}, timeout_s=limit_s,
                   memory_mb=memory_mb)
    if r.undecided:
        return Outcome("undecided", None, None, None)
    if r.timed_out or r.returncode in (CPU_EXHAUSTED, KILLED) or r.cpu_s > limit_s:
        return Outcome("late", None, None, None)
    trace = next((_trace(line[len(MARK):]) for line in reversed(r.stderr.splitlines()) if line.startswith(MARK)),
                 None)
    try:  # untrusted, as in harness.run_once
        out = json.loads(r.stdout) if r.returncode == 0 else {"ok": False}
        if not out["ok"]:
            return Outcome("crash", None, None, trace)
        answer = out["answer"]
    except (ValueError, TypeError, KeyError, RecursionError):
        return Outcome("crash", None, None, trace)
    try:
        return Outcome("ok", answer, fam.value(instance, answer), trace)
    except Invalid:
        return Outcome("invalid", answer, None, trace)


def _trace(text: str) -> dict | None:
    """The trace the appended code wrote, or None when it is not of the shape that code writes (the program's own
    output can imitate it)."""
    try:
        t = json.loads(text)
    except (ValueError, RecursionError):
        return None
    number = (int, float, type(None))
    if type(t) is dict and set(t) == {"events", "returned"} and type(t["returned"]) is int \
            and type(t["events"]) is list and all(
                type(e) is list and len(e) == 2 and type(e[0]) is int and type(e[1]) is list
                and all(type(v) in (str, type(None)) for v in e[1]) for e in t["events"]):
        return t
    if type(t) is dict and set(t) == {"calls", "first", "best"} and type(t["calls"]) is int \
            and type(t["first"]) in number and type(t["best"]) in number and (t["calls"] == 0) == (t["first"] is None):
        return t
    return None


# ---------------------------------------------------------------------------------------------------------------
# Measurement


def canonical(fam: Family, answer) -> str:
    """An answer up to relabellings that leave the solution as it is: bin and machine numbers, the two sides of a cut,
    the order of chosen indices."""
    if fam.name in ("bin-packing", "makespan"):
        groups = {}
        for i, g in enumerate(answer):
            groups.setdefault(json.dumps(g), []).append(i)
        return json.dumps(sorted(groups.values()))
    if fam.name == "max-cut":
        ones = [i for i, s in enumerate(answer) if s == 1]
        rest = [i for i, s in enumerate(answer) if s != 1]
        return json.dumps(min(ones, rest))
    if fam.name in ("knapsack", "p-median", "set-cover", "steiner-tree"):
        return json.dumps(sorted(answer, key=json.dumps))
    return json.dumps(answer)


def _usable(fam: Family, instance: dict, answer, anchors) -> tuple[float | None, float | None]:
    """(value, score) of an answer that is valid and not degenerate, else (None, None)."""
    if answer is None:
        return None, None
    try:
        v = fam.value(instance, answer)
    except Invalid:
        return None, None
    s = score(fam, v, *anchors)
    return (v, s) if s >= DEGENERATE else (None, None)


def effect(fam: Family, construction, final: Outcome, instance: dict, anchors, partial: bool = False) -> dict:
    """The phase's effect on one instance, from the construction's answer and the final one. `partial`: the
    construction's answer may already include part of the phase, so only an improvement is conclusive."""
    v0, s0 = _usable(fam, instance, construction, anchors)
    if v0 is None:
        return {"outcome": "unknown", "reason": "no valid, non-degenerate answer before the improvement phase"}
    if canonical(fam, construction) == canonical(fam, final.answer):
        outcome = "nothing to gain" if s0 >= 1.0 else "inert"
    else:
        better = final.value < v0 if fam.sense == "min" else final.value > v0
        outcome = "improved" if better else "changed"
    if partial and outcome != "improved":
        return {"outcome": "unknown", "reason": "part of the improvement lies inside the construction (the first round "
                                                "of a restart loop, or a statement that also builds the answer)"}
    return {"outcome": outcome, "construction_value": v0, "construction_score": s0}


def _construction(fam: Family, out: Outcome, anchors, unplaced: bool = False) -> dict:
    """An instance on which the program's answer is its construction's: no improvement phase ran after it."""
    return {"outcome": "construction", "unplaced": unplaced, "construction_value": out.value,
            "construction_score": score(fam, out.value, *anchors)}


def observe(fam: Family, reading: Reading, instance: dict, anchors, out: Outcome, demote: frozenset = frozenset()) \
        -> dict:
    """The phase's effect on one instance from an observed run (see the module docstring): an outcome, or a request
    for surgery ({"surgery": reason, "trigger": lines}). Statements whose lines are in `demote` count as construction
    (the surgery showed that the answer cannot be built without them)."""
    trace = out.trace
    if not trace or "events" not in trace:
        return {"outcome": "unknown", "reason": "the entry function was not observed"}
    lines = [line for line, _ in reading.returns]
    if trace["returned"] not in lines:
        return {"outcome": "unknown", "reason": "the return executed is not one of the entry function's"}
    column = lines.index(trace["returned"])
    by_line = {s.line: s for s in reading.statements}
    if any(s.fallback and s.line <= trace["returned"] <= s.end for s in reading.statements):
        return {"surgery": "the answer came out of a solver block with a fallback", "trigger": [],
                "remove": [s.line for s in reading.statements if s.fallback or s.candidate and not s.keeps_best
                           and not s.adds], "cut": [s.line for s in reading.statements if s.candidate and s.keeps_best]}

    def answer(values):
        try:
            return None if values[column] is None else json.loads(values[column])
        except (IndexError, ValueError, RecursionError):  # a trace imitated by the program's own output
            return None

    points, count = [], {}
    for line, values in trace["events"]:
        count[line] = count.get(line, 0) + 1
        s = by_line.get(line)
        if s is not None and (count[line] == 1 or count[line] == 2 and s.keeps_best):
            points.append((s, answer(values), count[line] == 2))
    points.append((None, out.answer, False))

    def usable(a):
        return _usable(fam, instance, a, anchors)[0] is not None

    def same(a, b):
        if a is None or b is None:
            return a is b
        try:
            return canonical(fam, a) == canonical(fam, b)
        except (TypeError, KeyError, AttributeError):
            return a == b

    # one step per observed statement: the statement, whether it counts as improvement-shaped, and the answers before
    # and after it; a loop keeping the best of fresh answers, observed after its first round, is construction up to it
    steps, first_rounds = [], []
    for k, ((s, before, second), (_, after, _)) in enumerate(zip(points, points[1:])):
        if s is None:
            continue
        first_round = s.keeps_best and not second and points[k + 1][0] is s and not usable(before)
        if first_round:
            first_rounds.append(s)
        steps.append((s, s.candidate and not first_round and s.line not in demote, before, after))
    end = -1  # the last construction step: it changes the answer, and is not improvement-shaped or acts on no answer
    for i, (s, candidate, before, after) in enumerate(steps):
        if not same(before, after) and (not candidate or not usable(before)):
            end = i
    trigger = [s.line for s, candidate, before, after in steps[:end + 1]
               if candidate and not s.adds and not (not same(before, after) and not usable(before))
               and (s.family or not same(before, after))]
    phase = [s for s, candidate, *_ in steps[end + 1:] if candidate]
    if trigger:
        later = [s for s in phase if not s.adds]
        return {"surgery": "an improvement-shaped statement changes what the answer is assembled from before it is "
                           "complete", "trigger": trigger,
                "remove": trigger + [s.line for s in later if not s.keeps_best],
                "cut": [s.line for s in later if s.keeps_best]}
    solver_blocks = [s for s, *_ in steps if s.fallback]
    construction = steps[end][3] if end >= 0 else (steps[0][2] if steps else out.answer)
    # a statement that built the answer while calling an improving function, or keeping the best of fresh answers, may
    # hold improvement the observation cannot see (a plain loop that builds the answer is construction)
    hidden = [s for s, candidate, before, after in steps[:end + 1] if s.candidate and not s.adds
              and (not s.loop or s.keeps_best) and set(s.kinds) != {"solver"} and s.line not in demote
              and not same(before, after) and not usable(before) and s not in first_rounds]
    if not phase and not solver_blocks:
        others = [s for s, candidate, before, after in steps[:end + 1] if candidate and same(before, after)
                  and set(s.kinds) != {"solver"} and s not in first_rounds]
        return _construction(fam, out, anchors, bool(others or hidden))
    partial = bool(hidden) or any(s in first_rounds and set(s.kinds) - {"restarts"} for s in phase)
    return effect(fam, construction, out, instance, anchors, partial) | {"method": "observed"}


def count_calls(fam: Family, reading: Reading, instance: dict, anchors, out: Outcome) -> dict:
    """The black box: the search worked on an instance when the point returned is strictly better than the first point
    the program evaluated."""
    import numpy as np

    from evotaste.open_tasks.blackbox import _raw

    t = out.trace
    if not t or "calls" not in t:
        return {"outcome": "unknown", "reason": "the calls of f were not recorded"}
    if t["calls"] == 0:
        if not reading.search:
            return _construction(fam, out, anchors)
        return {"outcome": "inert", "construction_value": out.value,
                "construction_score": score(fam, out.value, *anchors), "method": "calls"}
    v0 = t["first"] / instance["scale"]
    s0 = score(fam, v0, *anchors)
    returned = _raw(instance["function"])(np.asarray(out.answer, float))
    if t["calls"] >= 2 and returned < t["first"]:
        outcome = "improved"
    elif t["calls"] == 1 and not reading.search:
        return _construction(fam, out, anchors)
    else:
        outcome = "nothing to gain" if s0 >= 1.0 else "inert"
    return {"outcome": outcome, "construction_value": v0, "construction_score": s0, "method": "calls"}


def summarise(reading: Reading, instances: list[dict]) -> dict:
    """A record's reading from its instances' outcomes: whether it has an improvement phase (None: not known), and its
    effect. An improvement measured on one instance stands whatever the others show; the other effects need all of
    them measured (an improvement-shaped statement that could not be placed counts as unmeasured)."""
    if not reading.parsed or not reading.entry:
        return {"phase": None, "effect": None}
    outcomes = {"unknown" if x["outcome"] == "construction" and x.get("unplaced") else x["outcome"] for x in instances}
    if outcomes == {"construction"}:
        return {"phase": False, "effect": None}
    if "improved" in outcomes:
        return {"phase": True, "effect": "working"}
    if "unknown" in outcomes:
        shown = outcomes - {"unknown", "construction"}
        return {"phase": True if shown or reading.kinds else None, "effect": "unknown"}
    for outcome, effect_ in (("changed", "changed"), ("inert", "inert"), ("nothing to gain", "nothing to gain")):
        if outcome in outcomes:
            return {"phase": True, "effect": effect_}


def surgery(fam: Family, program: str, reading: Reading, remove_lines, cut_lines) -> str | None:
    """The program as its construction alone: the straight-line statements starting at `remove_lines` replaced by
    `pass`, the loops at `cut_lines` ended after their first round. None when a statement cannot be found again."""
    if not set(remove_lines) | set(cut_lines) <= {s.line for s in reading.statements}:
        return None
    tree = ast.parse(program)
    entry = _entry(tree, fam.function)
    remove = {(s.line, s.col) for s in reading.statements if s.line in set(remove_lines)}
    cut = {(s.line, s.col) for s in reading.statements if s.line in set(cut_lines)}
    done = set()

    def visit(body):
        for k, s in enumerate(body):
            key = (s.lineno, s.col_offset)
            if key in remove:
                body[k] = ast.copy_location(ast.Pass(), s)
                done.update((n.lineno, n.col_offset) for n in _walk(s) if isinstance(n, ast.stmt))
                continue
            if key in cut:
                s.body.append(ast.copy_location(ast.Break(), s))
                done.add(key)
            if isinstance(s, (ast.If, ast.With, ast.AsyncWith, ast.Try)):
                visit(s.body)
                if isinstance(s, (ast.If, ast.Try)):
                    visit(s.orelse)
                if isinstance(s, ast.Try):
                    visit(s.finalbody)
                    for h in s.handlers:
                        visit(h.body)

    visit(entry.body)
    return ast.unparse(ast.fix_missing_locations(tree)) if remove | cut <= done else None


class Instrument:
    """Reads and measures program records, `workers` sandbox runs at a time."""

    def __init__(self, workers: int, limit_s: float, memory_mb: int):
        self.limit_s, self.memory_mb = TIME_FACTOR * limit_s, memory_mb
        self.pool = concurrent.futures.ThreadPoolExecutor(workers, thread_name_prefix="open-tasks-phases")

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _submit(self, fam, source, inst):
        return self.pool.submit(run, fam, source, inst["instance"], inst["seed"], self.limit_s, self.memory_mb)

    def measure(self, jobs: list[tuple[Family, dict, str, list[float] | None]]) -> list[dict]:
        """Per job (family, problem, program, the census's value on each instance or None), the record's reading: its
        kinds, whether it has an improvement phase, the phase's effect, and per instance the outcome with the
        construction's value and score. A program must reproduce the values given."""
        readings = [read(fam, program) for fam, _, program, _ in jobs]
        first = {}
        for j, ((fam, problem, program, _), reading) in enumerate(zip(jobs, readings)):
            if reading.parsed and reading.entry:
                source = program + (counter(fam.function) if fam.name == "blackbox" else
                                    watcher(fam.function, [s.line for s in reading.statements], reading.returns))
                for i, inst in enumerate(problem["instances"]):
                    first[(j, i)] = self._submit(fam, source, inst)
        results, second, cut, cut_lines = {}, {}, {}, {}
        for (j, i), future in first.items():
            fam, problem, program, values = jobs[j]
            out = future.result()
            inst, anchors = problem["instances"][i], problem["anchors"][i]
            if out.status != "ok" or values is not None and out.value != values[i]:
                results[(j, i)] = {"outcome": "unknown", "reason": f"not reproduced ({out.status})"}
                continue
            measured = (count_calls if fam.name == "blackbox" else observe)(fam, readings[j], inst["instance"],
                                                                            anchors, out)
            if "surgery" not in measured:
                results[(j, i)] = measured
                continue
            key = (j, tuple(measured["remove"]), tuple(measured["cut"]))
            if key not in cut:
                cut[key] = surgery(fam, program, readings[j], measured["remove"], measured["cut"])
            future = self._submit(fam, cut[key], inst) if cut[key] is not None else None
            second[(j, i)] = (future, out, measured["trigger"])
            cut_lines[(j, i)] = measured["cut"]
        for (j, i), (future, out, trigger) in second.items():
            fam, problem = jobs[j][0], jobs[j][1]
            alone = future.result() if future is not None else None
            inst, anchors = problem["instances"][i], problem["anchors"][i]
            partial = any(s.candidate and s.keeps_best and set(s.kinds) - {"restarts"} for s in readings[j].statements
                          if s.line in set(cut_lines.get((j, i), ())))
            if alone is not None and alone.status == "ok" \
                    and _usable(fam, inst["instance"], alone.answer, anchors)[0] is not None:
                results[(j, i)] = effect(fam, alone.answer, out, inst["instance"], anchors, partial) \
                    | {"method": "surgery"}
                continue
            # the answer cannot be built without the statements that triggered the surgery: they are construction
            again = observe(fam, readings[j], inst["instance"], anchors, out, frozenset(trigger))
            results[(j, i)] = again if "surgery" not in again else \
                {"outcome": "unknown", "reason": "the improvement-shaped statements cannot be separated"}
        records = []
        for j, ((fam, problem, _, _), reading) in enumerate(zip(jobs, readings)):
            instances = [results.get((j, i), {"outcome": "unknown", "reason": "the program does not parse"})
                         for i in range(len(problem["instances"]))]
            records.append({"kinds": list(reading.kinds), "elsewhere": list(reading.elsewhere)}
                           | summarise(reading, instances) | {"instances": instances})
        return records


# ---------------------------------------------------------------------------------------------------------------
# The stage: every valid attempt of a census run, and the families' reference programs


STAGE = "phases"


def manifest(cfg: dict, label: str, code: dict | None = None) -> dict:
    """What a phases stage's records depend on: the instrument's code (census.PHASES_CODE; `code` as for
    census.manifest) and settings and, by hash, the attempts read (for the reference programs, the problems)."""
    from evotaste import method
    from evotaste.open_tasks import census

    code = code or census.codes()
    up = {"problems": census.manifest(cfg, "problems", None, code)["sha256"]} if label == "references" else \
        {f"attempts/{label}": census.manifest(cfg, "attempts", label, code)["sha256"]}
    body = {"stage": STAGE, "model": label, "upstream": up,
            "config": {"code": code["phases"], "time_factor": TIME_FACTOR, "degenerate": DEGENERATE,
                       "time_limit_s": cfg["time_limit_s"], "memory_mb": cfg["memory_mb"]}}
    return body | {"sha256": method._sha(body)}


def report_manifest(cfg: dict, label: str) -> dict:
    """A phases stage's manifest for reading it in a report (census.accepted)."""
    from evotaste.open_tasks import census

    return census.accepted(census.out_dir(cfg), STAGE, label, lambda code: manifest(cfg, label, code),
                           ("problems", "run", "phases"))


def run_stage(cfg: dict, references: bool) -> None:
    """Read and measure every valid attempt of every model that has attempts (and, with `references`, the reference
    programs on every problem); written once per model under phases/<label>/."""
    import logging

    from evotaste import method
    from evotaste.open_tasks import census, family
    from evotaste.open_tasks.core import program_text
    from evotaste.records import write_jsonl_gz

    log = logging.getLogger("evotaste.open_tasks.phases")
    base = census.out_dir(cfg)
    problems = census.read_problems(cfg)
    by_id = {p["id"]: p for p in problems}
    labels = [lbl for lbl in cfg["models"] if method.manifest_path(base, "attempts", lbl).exists()]
    instrument = Instrument(cfg["workers"], cfg["time_limit_s"], cfg["memory_mb"])
    try:
        for label in labels + (["references"] if references else []):
            expected = manifest(cfg, label)
            path = method.chunk_path(method.stage_dir(base, STAGE, label), 0)
            if path.exists():
                method.stored_manifest(base, STAGE, label, expected)
                log.info("%s exists", path)
                continue
            if label == "references":
                rows = [{"problem": p["id"], "family": p["family"], "setting": p["setting"], "kind": kind}
                        for p in problems for kind in ("trivial", "standard", "strong")]
                jobs = [(family(r["family"]), by_id[r["problem"]], program_text(family(r["family"]), r["kind"]), None)
                        for r in rows]
            else:
                rows = [{k: r[k] for k in ("problem", "family", "setting", "model", "sample", "score")}
                        for r in census.read_attempts(cfg, label) if r["valid"]]
                attempts = {(r["problem"], r["sample"]): r for r in census.read_attempts(cfg, label)}
                jobs = [(family(r["family"]), by_id[r["problem"]], attempts[(r["problem"], r["sample"])]["program"],
                         [x["value"] for x in attempts[(r["problem"], r["sample"])]["instances"]]) for r in rows]
            method.open_stage(base, expected, len(jobs), 1)
            records = [row | reading for row, reading in zip(rows, instrument.measure(jobs))]
            write_jsonl_gz(path, records)
            log.info("%s: %d records read and measured", label, len(records))
    finally:
        instrument.close()


def main(argv=None) -> None:
    """python -m evotaste.open_tasks.phases configs/open-tasks.yaml [--families F,G] [--references]"""
    import argparse
    from pathlib import Path

    from evotaste.open_tasks import census
    from evotaste.worker import log_uncommitted_changes, logged, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--families", help="comma-separated families of the config (a smoke run, under its own name)")
    ap.add_argument("--references", action="store_true", help="also the families' reference programs")
    args = ap.parse_args(argv)
    cfg = census.load_config(args.config, args.families)
    setup_logging(f"open-tasks-{cfg['name']}", "phases")
    log_uncommitted_changes(f"open-tasks-{cfg['name']}")
    logged(run_stage, cfg, args.references)


if __name__ == "__main__":
    main()
