"""Splits Python files into one Chunk per function, method and class."""
import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from models import Chunk

_parser = Parser(Language(tspython.language()))


def chunk_source(source: bytes, file_path: str) -> list[Chunk]:
    """All chunks in one file, in source order. Functions nested in functions stay inside their parent."""
    lines = source.split(b"\n")  # same line numbering as tree-sitter rows
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}

    def text(start: int, end: int) -> str:
        return b"\n".join(lines[start:end]).decode("utf-8", errors="replace").replace("\r", "")

    def add(node: Node, outer: Node, prefix: str, parent: str | None) -> None:
        body = node.child_by_field_name("body")
        name_node = node.child_by_field_name("name")
        if body is None or name_node is None:  # half-written code
            return
        name = prefix + name_node.text.decode("utf-8", errors="replace")
        is_class = node.type == "class_definition"

        start, end = outer.start_point.row, outer.end_point.row + 1  # outer includes decorators
        if is_class:
            # a class chunk stops where its first method starts: methods get their own chunks
            for child in body.named_children:
                if child.type in ("function_definition", "class_definition", "decorated_definition"):
                    end = child.start_point.row
                    break
        code = text(start, end).rstrip() + "\n"
        signature = source[node.start_byte:body.start_byte].decode("utf-8", errors="replace")
        # drop comments that sit between the ':' and the body
        signature = signature[:signature.rfind(":") + 1].replace("\r", "")

        context = [f"# {file_path}"]
        if parent:
            context.append(f"class {parent}:")
        context.append(signature)

        # property setters, if/else redefinitions: same name twice must not share an id
        seen[name] = seen.get(name, 0) + 1
        id_name = name if seen[name] == 1 else f"{name}#{seen[name]}"

        chunks.append(Chunk(
            id=Chunk.make_id(file_path, id_name), file_path=file_path, name=name,
            kind="class" if is_class else "method" if parent else "function",
            parent=parent, start_line=start + 1, end_line=start + code.count("\n"),
            signature=signature, header="\n".join(context),
            code=code, code_hash=Chunk.hash_code(code),
        ))
        if is_class:
            walk(body, name + ".", name)

    def walk(node: Node, prefix: str, parent: str | None) -> None:
        for child in node.named_children:
            inner = child.child_by_field_name("definition") if child.type == "decorated_definition" else child
            if inner is not None and inner.type in ("function_definition", "class_definition"):
                add(inner, child, prefix, parent)
            else:  # definitions under if / try / with still count
                walk(child, prefix, parent)

    walk(_parser.parse(source).root_node, "", None)
    return chunks


if __name__ == "__main__":
    src = b'''import os

class A(object):
    """Doc."""
    x = 1

    @property
    def v(self):
        return self.x

    @v.setter
    def v(self, value):
        self.x = value

if os:
    async def go(a,
                 b=1):  # note
        def inner():
            pass
        return inner
'''
    got = chunk_source(src, "a.py")
    assert [(c.name, c.kind) for c in got] == [("A", "class"), ("A.v", "method"), ("A.v", "method"), ("go", "function")]
    cls, getter, setter, go = got
    assert cls.code == 'class A(object):\n    """Doc."""\n    x = 1\n', repr(cls.code)
    assert (cls.start_line, cls.end_line) == (3, 5)
    assert getter.code.startswith("    @property") and getter.signature == "def v(self):"
    assert getter.header == "# a.py\nclass A:\ndef v(self):", repr(getter.header)
    assert getter.id != setter.id
    assert go.signature.endswith("b=1):") and "def inner" in go.code
    assert (go.start_line, go.end_line) == (16, 20)
    print("chunker ok")
