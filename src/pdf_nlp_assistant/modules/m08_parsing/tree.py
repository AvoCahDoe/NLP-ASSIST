"""Readable dependency-tree rendering and structural validation."""

from __future__ import annotations

from typing import Any, Sequence


def _children(tokens: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    children: dict[int, list[dict[str, Any]]] = {}
    for token in tokens:
        head = int(token.get("head") or 0)
        children.setdefault(head, []).append(token)
    for values in children.values():
        values.sort(key=lambda token: int(token.get("id") or 0))
    return children


def render_tree(tokens: Sequence[dict[str, Any]]) -> str:
    """Render a readable ASCII dependency tree (ROOT at the top)."""

    if not tokens:
        return "(empty)"
    children = _children(tokens)
    lines: list[str] = ["ROOT"]

    def walk(head_id: int, prefix: str, last: bool) -> None:
        values = children.get(head_id, [])
        for position, token in enumerate(values):
            is_last = position == len(values) - 1
            connector = "`- " if is_last else "|- "
            label = token.get("deprel") or "dep"
            upos = token.get("upos") or "?"
            line = f"{prefix}{connector}{token.get('text')} [{label}] ({upos})"
            lines.append(line)
            child_prefix = prefix + ("   " if is_last else "|  ")
            walk(int(token.get("id") or 0), child_prefix, is_last)

    walk(0, "", True)
    return "\n".join(lines)


def render_bracket(tokens: Sequence[dict[str, Any]]) -> str:
    """Render a compact bracketed dependency form."""

    if not tokens:
        return "(empty)"
    children = _children(tokens)

    def build(head_id: int) -> str:
        parts = []
        for token in children.get(head_id, []):
            label = token.get("deprel") or "dep"
            inner = build(int(token.get("id") or 0))
            parts.append(f"{label}({token.get('text')}{' ' + inner if inner else ''})")
        return " ".join(parts)

    return build(0)


def validate_tree(tokens: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check single root, head range, reachability and acyclicity."""

    if not tokens:
        return {
            "valid": False,
            "single_root": False,
            "acyclic": False,
            "all_reachable": False,
            "reason": "EMPTY",
        }
    identifiers = {int(token.get("id") or 0) for token in tokens}
    heads = {int(token.get("id") or 0): int(token.get("head") or 0) for token in tokens}
    roots = [token for token in tokens if int(token.get("head") or 0) == 0]
    head_in_range = all(head == 0 or head in identifiers for head in heads.values())
    no_self_loop = all(head != identifier for identifier, head in heads.items())

    acyclic = True
    for identifier in identifiers:
        seen: set[int] = set()
        current = identifier
        while current != 0:
            if current in seen:
                acyclic = False
                break
            seen.add(current)
            current = heads.get(current, 0)

    reachable = True
    if roots:
        children_map: dict[int, list[int]] = {}
        for identifier, head in heads.items():
            children_map.setdefault(head, []).append(identifier)
        visited: set[int] = set()
        stack = [0]
        while stack:
            node = stack.pop()
            for child in children_map.get(node, []):
                if child not in visited:
                    visited.add(child)
                    stack.append(child)
        reachable = identifiers <= visited
    else:
        reachable = False

    valid = (
        len(roots) == 1
        and head_in_range
        and no_self_loop
        and acyclic
        and reachable
    )
    return {
        "valid": valid,
        "single_root": len(roots) == 1,
        "root_id": int(roots[0].get("id") or 0) if roots else None,
        "acyclic": acyclic,
        "all_reachable": reachable,
        "head_in_range": head_in_range,
        "no_self_loop": no_self_loop,
        "arc_count": len(tokens),
        "root_count": len(roots),
    }


__all__ = ["render_tree", "render_bracket", "validate_tree"]
