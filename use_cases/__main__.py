"""CLI entrypoint for `python -m use_cases`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys

from use_cases import USE_CASE_REGISTRY, run_all_use_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description=(
            "Run practical Tree-of-Thoughts engineering use cases offline "
            "(Zero-Downtime Rollouts, Multi-Region N+1 Failover Placement, "
            "and Follow-the-Sun On-Call Rostering)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed for stochastic generators (default: 42).",
    )
    parser.add_argument(
        "--only",
        type=str,
        choices=tuple(USE_CASE_REGISTRY.keys()),
        default=None,
        help="Optionally execute a single use case by slug.",
    )
    return parser


def _render_human_report(payload: dict[str, object]) -> str:
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append(" Deliberate Tree-of-Thoughts (ToT) Practical Engineering Use Cases")
    lines.append("=" * 84)
    entries = payload.get("use_cases", [])
    if not isinstance(entries, list):
        return "\n".join(lines)
    for idx, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            continue
        lines.append(f"\n[{idx}] {entry.get('title', '')} ({entry.get('slug', '')})")
        lines.append(f"    {entry.get('summary', '')}")
        metrics = entry.get("metrics", {})
        if isinstance(metrics, dict):
            metric_pairs = ", ".join(f"{k}={v}" for k, v in metrics.items())
            lines.append(f"    Metrics: {metric_pairs}")
        result = entry.get("result", {})
        if isinstance(result, dict):
            scenarios = result.get("scenarios", [])
            if isinstance(scenarios, list):
                for sc in scenarios:
                    if not isinstance(sc, dict):
                        continue
                    ctrls = sc.get("controllers", {})
                    if not isinstance(ctrls, dict):
                        continue
                    statuses = " | ".join(
                        f"{cname}={'OK' if cdata.get('solved') and cdata.get('verified') else 'FAIL'}"
                        for cname, cdata in ctrls.items()
                        if isinstance(cdata, dict)
                    )
                    lines.append(f"    - {sc.get('scenario', '')}: {statuses}")
    lines.append("\n" + "=" * 84)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    selected = [args.only] if args.only is not None else None
    payload = run_all_use_cases(seed=args.seed, selected=selected)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(_render_human_report(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
