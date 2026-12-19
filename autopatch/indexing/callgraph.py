"""Who calls whom: fills Chunk.calls and answers callers/callees lookups."""
from collections import defaultdict

import tree_sitter_python as tspython
from tree_sitter import Language, Parser

from models import Chunk  
_parser = Parser(Language(tspython.language()))


def short(name: str) -> str:
    """'Tracer.trace' -> 'trace'. Calls are matched on the bare name."""
    return name.rsplit(".", 1)[-1]


def extract_calls(code: str) -> list[str]:
    """Names of everything called inside this code: foo(), self.foo(), mod.foo() -> 'foo'."""
    tree = _parser.parse(code.encode())
    found: set[str] = set()
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "call":
            fn = node.child_by_field_name("function")
            if fn is not None and fn.type == "attribute":
                fn = fn.child_by_field_name("attribute")
            if fn is not None and fn.type == "identifier":
                found.add(fn.text.decode())
        stack.extend(node.children)
    return sorted(found)


def build(chunks: list[Chunk]) -> dict[str, list[str]]:
    """Fill every chunk's calls list and return the reverse map: bare name -> ids of chunks calling it."""
    callers: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        c.calls = [n for n in extract_calls(c.code) if n != short(c.name)]
        for n in c.calls:
            callers[n].append(c.id)
    return callers


def neighbours(chunk: Chunk, chunks: list[Chunk], callers: dict[str, list[str]], limit: int = 4) -> list[Chunk]:
    """Callees first, then callers. This is what the scout's context builder adds to the prompt."""
    # ponytail: matches on bare names, so two functions both called 'run' get mixed up; resolve imports if that bites
    by_name: dict[str, list[Chunk]] = defaultdict(list)
    by_id = {c.id: c for c in chunks}
    for c in chunks:
        by_name[short(c.name)].append(c)

    out: list[Chunk] = []
    for n in chunk.calls:
        out += by_name.get(n, [])
    out += [by_id[i] for i in callers.get(short(chunk.name), []) if i in by_id]

    seen, result = {chunk.id}, []
    for c in out:
        if c.id not in seen:
            seen.add(c.id)
            result.append(c)
    return result[:limit]


if __name__ == "__main__":
    def mk(name, code):
        return Chunk(id=Chunk.make_id("x.py", name), file_path="x.py", name=name, kind="function",
                     start_line=1, end_line=1, signature=code.splitlines()[0], header="",
                     code=code, code_hash=Chunk.hash_code(code))

    a = mk("load", "def load(p):\n    return parse(read(p))\n")
    b = mk("parse", "def parse(t):\n    return t.strip()\n")
    c = mk("Tracer.trace", "def trace(self):\n    self.write(load('f'))\n")
    callers = build([a, b, c])
    assert a.calls == ["parse", "read"], a.calls
    assert c.calls == ["load", "write"], c.calls
    assert callers["load"] == [c.id]
    assert [n.name for n in neighbours(a, [a, b, c], callers)] == ["parse", "Tracer.trace"]
    print("callgraph ok")