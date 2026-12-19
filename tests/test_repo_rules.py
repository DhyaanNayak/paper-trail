"""Deterministic repo rules, enforced by scanning the source with ``ast``."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
PACKAGE = "filings_analyst"


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _resolve(node: ast.ImportFrom, current: str, is_package: bool) -> str | None:
    if node.level == 0:
        return node.module
    base = current.split(".") if is_package else current.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


def private_cross_module_uses(path: Path) -> list[str]:
    """``from pkg.x import _y`` and ``x._y`` where ``x`` is another module of this package."""
    current = _module_name(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    module_aliases: set[str] = set()  # local names bound to a package module
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            source = _resolve(node, current, path.name == "__init__.py")
            if source is None or source.split(".")[0] != PACKAGE:
                continue
            for a in node.names:
                if source != current and _is_private(a.name):
                    found.append(f"{path.relative_to(SRC)}:{node.lineno}: from {source} import {a.name}")
                if not _is_private(a.name):
                    module_aliases.add(a.asname or a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == PACKAGE:
                    module_aliases.add(a.asname or a.name.split(".")[0])
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and _is_private(node.attr)):
            continue
        base = node.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name) and base.id in module_aliases:
            found.append(f"{path.relative_to(SRC)}:{node.lineno}: {ast.unparse(node)}")
    return found


def test_no_private_names_across_modules():
    violations = [v for path in sorted((SRC / PACKAGE).rglob("*.py")) for v in private_cross_module_uses(path)]
    assert not violations, "underscore-prefixed names used across modules (make them public or move them):\n" + "\n".join(violations)
