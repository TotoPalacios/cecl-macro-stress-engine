"""Validate docs/data/showcase_snapshot.json schema and basic invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "docs" / "data" / "showcase_snapshot.json"

REQUIRED_TOP_KEYS = [
    "schema_version",
    "meta",
    "portfolio",
    "scenario_summary",
    "segment_attribution",
    "stage_attribution",
    "executive_summary",
    "acl_rollforward",
    "pnl_schedule",
    "macro_paths",
    "stage_migrations",
    "validation",
]


def main() -> int:
    if not SNAPSHOT_PATH.exists():
        print(f"FAIL: Missing snapshot file at {SNAPSHOT_PATH}")
        return 1

    data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    missing = [k for k in REQUIRED_TOP_KEYS if k not in data]
    if missing:
        print(f"FAIL: Missing top-level keys: {missing}")
        return 1

    scenarios = {row["scenario"] for row in data["scenario_summary"]}
    expected_scenarios = {"ttc_baseline", "base", "adverse", "severe", "weighted"}
    if not expected_scenarios.issubset(scenarios):
        print(f"FAIL: Missing scenarios in scenario_summary: {expected_scenarios - scenarios}")
        return 1

    val_summary = data["validation"]["summary"]
    if val_summary["total_models"] != 9:
        print(f"FAIL: Expected 9 MRM satellite models, found {val_summary['total_models']}")
        return 1

    for scen in ("base", "adverse", "severe"):
        if scen not in data["macro_paths"] or not data["macro_paths"][scen]:
            print(f"FAIL: Missing macro_paths for {scen}")
            return 1
        if scen not in data["stage_migrations"] or not data["stage_migrations"][scen]:
            print(f"FAIL: Missing stage_migrations for {scen}")
            return 1

    size_kb = SNAPSHOT_PATH.stat().st_size / 1024.0
    print(
        f"PASS: {SNAPSHOT_PATH.name} ({size_kb:.1f} KB) - "
        f"{len(data['scenario_summary'])} scenarios, "
        f"{val_summary['pass_count']}/{val_summary['total_models']} MRM PASS, "
        f"{len(data['acl_rollforward'])} rollforward rows."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
