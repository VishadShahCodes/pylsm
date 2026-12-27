"""Runs code written by the language model with guard rails.

Three layers: only a small part of Python is allowed (no imports, files, or hidden
attributes), the code sees only a few harmless built-ins, and it runs in a separate process
that is killed if it takes too long. This stops accidents and simple tricks from a local
model. It is not strong enough to run code from a determined attacker.
"""

from __future__ import annotations

import ast
import math
import multiprocessing as mp
import types

SAFE = {
    f.__name__: f
    for f in (
        abs,
        all,
        any,
        bool,
        dict,
        enumerate,
        filter,
        float,
        int,
        len,
        list,
        map,
        max,
        min,
        next,
        iter,
        range,
        reversed,
        round,
        set,
        sorted,
        sum,
        tuple,
        zip,
    )
}
MATH = types.SimpleNamespace(
    **{n: getattr(math, n) for n in ("log", "log2", "sqrt", "exp", "ceil", "floor", "inf")}
)
ATTRIBUTES = {
    "size",
    "overlap",
    "age",
    "min",
    "max",
    "append",
    "extend",
    "get",
    "items",
    "keys",
    "values",
    "add",
    "pop",
    "setdefault",
    "update",
    "sort",
    "index",
    "count",
    *vars(MATH),
}
BANNED = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.With,
    ast.Try,
    ast.Raise,
    ast.Delete,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    ast.JoinedStr,
)


class Rejected(Exception):
    pass


def check(code: str) -> ast.Module:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as e:
        raise Rejected(f"syntax error: {e}") from e
    if not any(isinstance(n, ast.FunctionDef) and n.name == "pick" for n in tree.body):
        raise Rejected("no function called pick")
    if not all(isinstance(n, (ast.FunctionDef, ast.Assign)) for n in tree.body):
        raise Rejected("only functions and constants are allowed at the top level")
    for n in ast.walk(tree):
        if isinstance(n, BANNED):
            raise Rejected(f"{type(n).__name__} is not allowed")
        if isinstance(n, ast.FunctionDef) and n.decorator_list:
            raise Rejected("decorators are not allowed")
        if isinstance(n, ast.Attribute) and n.attr not in ATTRIBUTES:
            raise Rejected(f"attribute .{n.attr} is not allowed")
        if isinstance(n, ast.Name) and n.id.startswith("_") and n.id != "_":
            raise Rejected("names starting with _ are not allowed")
    return tree


def compile_policy(code: str):
    space = {"__builtins__": dict(SAFE), "math": MATH}
    exec(compile(check(code), "<policy>", "exec"), space)  # noqa: S102 - vetted above
    return space["pick"]


def _worker(pipe):
    from .scoring import evaluate, prepared

    prepared("train")
    pipe.send("ready")
    while True:
        code, which = pipe.recv()
        try:
            pipe.send(evaluate(compile_policy(code), which))
        except BaseException as e:
            pipe.send(f"{type(e).__name__}: {e}"[:300])


class Judge:
    """Scores untrusted policies in a child process."""

    def __init__(self, timeout: float = 25):
        self.timeout, self.process = timeout, None

    def _start(self):
        self.pipe, child = mp.Pipe()
        self.process = mp.get_context("spawn").Process(target=_worker, args=(child,), daemon=True)
        self.process.start()
        self.pipe.recv()

    def score(self, code: str, which: str = "train") -> dict:
        check(code)
        if self.process is None or not self.process.is_alive():
            self._start()
        self.pipe.send((code, which))
        if not self.pipe.poll(self.timeout):
            self.close()
            raise Rejected("too slow: an infinite loop or far too much work per decision")
        try:
            out = self.pipe.recv()
        except EOFError as e:
            self.close()
            raise Rejected("crashed the scoring process") from e
        if isinstance(out, str):
            raise Rejected(out)
        return out

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process.join()
            self.process = None
