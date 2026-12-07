#!/usr/bin/env python3
"""Zero-dependency structured query CLI for op-wiki.

Returns compact pointer rows (never full file payloads) to avoid Context Rot.

Examples:
  python scripts/query_kb.py --domain inference --bottleneck memory-bw
  python scripts/query_kb.py --arch moe --outcome no-gain
  python scripts/query_kb.py --hardware H100 --keyword "kv cache"
  python scripts/query_kb.py --domain data-pipeline --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANAGED_DIRS = ("playbooks", "wiki", "cases")
EXCLUDED_FILENAMES = {"index.md", "README.md"}


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, text

    meta: dict[str, str] = {}
    for raw in lines[1:end_idx]:
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        val = val.split("#", 1)[0].strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        meta[key.strip()] = val

    return meta, "\n".join(lines[end_idx + 1 :])


def parse_list_field(raw: str) -> list[str]:
    if not raw:
        return []
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    items = []
    for part in cleaned.split(","):
        p = part.strip().strip("'\"")
        if p:
            items.append(p.lower())
    return items


def matches_filters(meta: dict[str, str], body: str, args: argparse.Namespace) -> bool:
    if args.domain and meta.get("domain", "").lower() != args.domain.lower():
        return False
    if args.granularity and meta.get("granularity", "").lower() != args.granularity.lower():
        return False
    if args.status and meta.get("status", "").lower() != args.status.lower():
        return False
    if args.outcome and meta.get("outcome", "").lower() != args.outcome.lower():
        return False
    if args.bottleneck:
        b_list = parse_list_field(meta.get("bottleneck", ""))
        if args.bottleneck.lower() not in b_list:
            return False
    if args.arch:
        a_list = parse_list_field(meta.get("model_arch", ""))
        target = args.arch.lower()
        if target not in a_list:
            if args.strict_arch or "any" not in a_list:
                return False
    if args.hardware:
        if args.hardware.lower() not in meta.get("hardware", "").lower():
            return False
    if args.stack:
        if args.stack.lower() not in meta.get("stack", "").lower():
            return False
    if args.keyword:
        kw = args.keyword.lower()
        haystack = "\n".join(
            [
                meta.get("title", ""),
                meta.get("tags", ""),
                meta.get("workload", ""),
                body,
            ]
        ).lower()
        if kw not in haystack:
            return False
    if not args.include_deprecated and meta.get("status", "").lower() == "deprecated":
        if not args.status:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter op-wiki docs by structured frontmatter and keywords.")
    parser.add_argument("--domain", help="concepts | inference | data-pipeline | system")
    parser.add_argument("--granularity", help="L0 | L1 | L2 | L3 | L4 | concept")
    parser.add_argument("--bottleneck", help="compute | memory-bw | cpu-bound | io-bound | comm | memory-cap | launch-bound")
    parser.add_argument("--arch", help="dense | moe | vlm | diffusion | audio | data-only | any")
    parser.add_argument("--strict-arch", action="store_true", help="Do not auto-include docs marked model_arch: any")
    parser.add_argument("--hardware", help="Case-insensitive substring match against hardware")
    parser.add_argument("--stack", help="Case-insensitive substring match against stack")
    parser.add_argument("--outcome", help="Case outcome: success | partial | no-gain | failed | reverted")
    parser.add_argument("--status", help="verified | seed | hypothesis | deprecated")
    parser.add_argument("--include-deprecated", action="store_true", help="Include deprecated entries")
    parser.add_argument("-q", "--keyword", help="Case-insensitive keyword search in title, tags, workload, and body")
    parser.add_argument("--json", action="store_true", help="Output JSON array for programmatic agent use")
    args = parser.parse_args()

    results: list[dict[str, str]] = []
    for folder in MANAGED_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.md")):
            if path.name in EXCLUDED_FILENAMES:
                continue
            text = path.read_text(encoding="utf-8")
            meta, body = parse_frontmatter(text)
            if not meta:
                continue
            if matches_filters(meta, body, args):
                results.append(
                    {
                        "path": path.relative_to(ROOT).as_posix(),
                        "granularity": meta.get("granularity", ""),
                        "domain": meta.get("domain", ""),
                        "status": meta.get("status", ""),
                        "outcome": meta.get("outcome", "-"),
                        "model_arch": meta.get("model_arch", "-"),
                        "bottleneck": meta.get("bottleneck", "-"),
                        "hardware": meta.get("hardware", "-"),
                        "updated": meta.get("updated", ""),
                        "title": meta.get("title", ""),
                    }
                )

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print("No matching op-wiki entries found.")
        return 0

    print(f"Found {len(results)} matching entry(ies):")
    print("| Path | Level | Status | Outcome | Arch | Updated | Title |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in results:
        print(
            f"| `{r['path']}` | {r['granularity']} | {r['status']} | {r['outcome']} "
            f"| {r['model_arch']} | {r['updated']} | {r['title']} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
