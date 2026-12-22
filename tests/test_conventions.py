"""Project convention from CLAUDE.md: no list/dict/set comprehensions or generator expressions."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ["src", "scripts", "app", "kaggle", "tests"]
FORBIDDEN = (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)


def _python_files():
    files = []
    for folder in FOLDERS:
        for path in (ROOT / folder).rglob("*.py"):
            if "build" not in path.parts:
                files.append(path)
    return files


def test_no_comprehensions():
    offenders = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, FORBIDDEN):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == []
