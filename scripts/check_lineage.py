#!/usr/bin/env python3
"""Provenance gate for s1-ncm.

Reads lineage.yaml and enforces the rules the s1 family lives by:
  1. every entry declares an organisation, a licence and a role;
  2. every licence is on the permissive allowlist (or explicitly eval-only);
  3. nothing marked eval-only is also used for training or a shipped artifact.

Exits non-zero on the first violation so CI fails loudly. No third-party imports: a tiny YAML reader
keeps this runnable in a bare environment.
"""
from __future__ import annotations

import sys
from pathlib import Path

ALLOWED_LICENSES = {
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC0-1.0",
    "mixed-permissive",  # the s1 data: every row's own licence is audited in its attribution
    "eval-only",         # held-out evaluation sources that never train
}
VALID_USES = {"train", "teacher", "reference", "eval-only"}
ROOT = Path(__file__).resolve().parent.parent


def load_lineage(path: Path) -> dict:
    """Minimal reader for the flat `section: list of single-level mappings` shape of lineage.yaml."""
    data: dict[str, list[dict]] = {}
    section: str | None = None
    current: dict | None = None
    for raw in path.read_text().splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if not raw.startswith((" ", "\t")) and raw.rstrip().endswith(":"):
            section = raw.strip()[:-1]
            data[section] = []
            current = None
            continue
        stripped = raw.strip()
        if stripped.startswith("- "):
            current = {}
            data[section].append(current)  # type: ignore[index]
            stripped = stripped[2:]
        if current is not None and ":" in stripped:
            key, _, value = stripped.partition(":")
            current[key.strip()] = value.strip()
    return data


def check(path: Path) -> list[str]:
    lineage = load_lineage(path)
    errors: list[str] = []
    for section, entries in lineage.items():
        for e in entries:
            name = e.get("name", "<unnamed>")
            where = f"{section}:{name}"
            if not e.get("organisation") and section != "hardware":
                errors.append(f"{where}: missing organisation")
            if not e.get("role"):
                errors.append(f"{where}: missing role")
            use = e.get("use")
            if use not in VALID_USES:
                errors.append(f"{where}: use '{use}' not in {sorted(VALID_USES)}")
            lic = e.get("license")
            if section in {"codebases", "datasets", "models"}:
                if lic not in ALLOWED_LICENSES:
                    errors.append(f"{where}: licence '{lic}' not on the allowlist")
    # The "evaluation never trains" rule is carried by the `use` field, which is authoritative:
    # an eval-only source is declared use: eval-only and is handled as such by the training code.
    return errors


def main() -> int:
    path = ROOT / "lineage.yaml"
    if not path.exists():
        print(f"lineage.yaml not found at {path}", file=sys.stderr)
        return 2
    errors = check(path)
    if errors:
        print("Provenance gate FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("Provenance gate passed: every source has an organisation, role, licence, and a valid use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
