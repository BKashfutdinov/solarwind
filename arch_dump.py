#!/usr/bin/env python3
"""Dump project architecture, layer boundaries, and cross-layer imports."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from pathlib import Path


def discover_files(root: Path, src_dir: Path) -> list[Path]:
    ignore_dirs = {".git", ".idea", ".ua", "__pycache__", ".pytest_cache", ".venv", "venv"}
    files: list[Path] = []
    for p in root.rglob("*.py"):
        if any(part in ignore_dirs for part in p.parts):
            continue
        files.append(p.relative_to(root))
    return sorted(files, key=lambda p: p.as_posix())


def layer_of_module(mod: str) -> str:
    parts = mod.split(".")
    if len(parts) >= 2 and parts[0] == "solarwind":
        return parts[1]  # domain, application, infrastructure, interfaces
    if parts and parts[0] == "tests":
        return "tests"
    return "external"


def path_to_module(rel: Path, src_root: str) -> str:
    parts = list(rel.parts)
    if parts[:2] == [src_root, "solarwind"]:
        parts = parts[1:]
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts)


def parse_module_summary(path: Path) -> dict:
    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(path))
    doc = (ast.get_docstring(tree) or "").splitlines()[0] if ast.get_docstring(tree) else ""

    exports: list[str] = []
    classes: list[str] = []
    functions: list[str] = []
    imports: set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        exports = [
                            elt.value for elt in node.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            args = [a.arg for a in node.args.args]
            functions.append(f"{node.name}({', '.join(args)})")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return {
        "doc": doc,
        "exports": exports,
        "classes": classes,
        "functions": functions,
        "imports": sorted(imports),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump architecture and layer imports.")
    parser.add_argument("--src-root", default="src", help="Source root directory (default: src)")
    parser.add_argument("--output", default="arch_snapshot.md", help="Output Markdown path")
    args = parser.parse_args()

    root = Path.cwd()
    src_dir = root / args.src_root
    files = discover_files(root, src_dir)

    layer_edges: dict[tuple[str, str], set[str]] = defaultdict(set)
    violations: list[str] = []
    allowed = {
        ("interfaces", "application"),
        ("interfaces", "domain"),
        ("interfaces", "infrastructure"),
        ("application", "domain"),
        ("application", "infrastructure"),  # flagged as warning if you want strict onion
        ("infrastructure", "domain"),
        ("domain", "domain"),
        ("tests", "interfaces"),
        ("tests", "application"),
        ("tests", "infrastructure"),
        ("tests", "domain"),
    }

    lines: list[str] = [f"# Architecture Snapshot: {root.name}", ""]

    # 1. File tree (compact)
    lines += ["## Tree", "", "```text"]
    for f in files:
        lines.append(f.as_posix())
    lines += ["```", ""]

    # 2. Modules & public API
    lines += ["## Modules", ""]
    for rel in files:
        if rel.name == "__init__.py" and rel.stat().st_size == 0:
            continue
        mod = path_to_module(rel, args.src_root)
        src_layer = layer_of_module(mod)
        info = parse_module_summary(root / rel)

        lines.append(f"### `{rel.as_posix()}` (`{src_layer}`)")
        if info["doc"]:
            lines.append(f"- Summary: {info['doc']}")
        if info["exports"]:
            lines.append(f"- `__all__`: {', '.join(info['exports'])}")
        if info["classes"]:
            lines.append(f"- Classes: {', '.join(info['classes'])}")
        if info["functions"]:
            lines.append(f"- Functions: {', '.join(info['functions'])}")

        internal_imports = [m for m in info["imports"] if m.startswith("solarwind.")]
        if internal_imports:
            lines.append(f"- Internal imports: {', '.join(internal_imports)}")
        lines.append("")

        for imp in internal_imports:
            dst_layer = layer_of_module(imp)
            if src_layer != dst_layer:
                layer_edges[(src_layer, dst_layer)].add(f"{mod} -> {imp}")
                if (src_layer, dst_layer) not in allowed or (src_layer == "application" and dst_layer == "infrastructure"):
                    violations.append(f"{src_layer} -> {dst_layer}: {mod} imports {imp}")

    # 3. Layer dependency matrix
    lines += ["## Layer Edges", ""]
    for (src_l, dst_l), edges in sorted(layer_edges.items()):
        lines.append(f"- `{src_l}` -> `{dst_l}` ({len(edges)} imports)")
    lines.append("")

    # 4. Boundary notes (application -> infrastructure / reverse)
    lines += ["## Boundary Warnings (review candidates)", ""]
    if violations:
        for v in sorted(set(violations)):
            lines.append(f"- {v}")
    else:
        lines.append("- None")
    lines.append("")

    out_path = root / args.output
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    if violations:
        print("Boundary Warnings (non-empty): failing")
        for v in sorted(set(violations)):
            print(f"- {v}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()