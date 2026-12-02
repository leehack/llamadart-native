#!/usr/bin/env python3
"""Rewrite one field of the single identity embedded in a test library."""

from __future__ import annotations

import argparse
from pathlib import Path

from validate_build_identity import IDENTITY, KEYS


def read_identity(contents: bytes) -> tuple[int, int, dict[str, str]]:
    matches = list(IDENTITY.finditer(contents))
    if len(matches) != 1:
        raise ValueError("expected exactly one embedded build identity")
    match = matches[0]
    fields: dict[str, str] = {}
    for field in match[0].decode().split(";")[1:]:
        key, _, value = field.partition("=")
        if not value or key in fields:
            raise ValueError("malformed embedded build identity")
        fields[key] = value
    if tuple(fields) != KEYS:
        raise ValueError("incomplete embedded build identity")
    return match.start(), match.end(), fields


def mutate(path: Path, field: str, replacement: str | None = None) -> None:
    contents = path.read_bytes()
    start, end, fields = read_identity(contents)
    if field not in fields:
        raise ValueError(f"unknown field: {field}")
    value = fields[field]
    if replacement is None:
        replacement = value[:-1] + ("0" if value[-1] != "0" else "1")
    if len(replacement) != len(value):
        raise ValueError("replacement must have the same length")
    if replacement == value or any(
        not (c.isascii() and (c.isalnum() or c in "._+,-")) for c in replacement
    ):
        raise ValueError("replacement must be a different valid identity value")
    before = f"{field}={value}".encode()
    after = f"{field}={replacement}".encode()
    stamp = contents[start:end].split(b";")
    stamp[stamp.index(before)] = after
    path.write_bytes(contents[:start] + b";".join(stamp) + contents[end:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path)
    parser.add_argument("field", choices=KEYS)
    parser.add_argument("--replacement")
    args = parser.parse_args()
    try:
        mutate(args.module, args.field, args.replacement)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
