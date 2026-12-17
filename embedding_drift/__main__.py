"""CLI: embedding-drift baseline.jsonl current.jsonl [--fail-on-drift]"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .core import Item, compare, format_report


def load_jsonl(path: str) -> List[Item]:
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(Item.from_dict(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as e:
                raise SystemExit(f"{path}:{n}: {e}")
    return items


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="embedding-drift", description=__doc__)
    p.add_argument("baseline", help="JSONL with id, vector (and optional text)")
    p.add_argument("current", help="JSONL with id, vector (and optional text)")
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--novel-threshold", type=float, default=0.5, help="best-cosine cut-off for 'novel'")
    p.add_argument("--max-items", type=int, default=300, help="subsample each side for the MMD test")
    p.add_argument("--top", type=int, default=10, help="how many novel items to list")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--fail-on-drift", action="store_true", help="exit 1 when drift is found (for CI / cron)")
    a = p.parse_args(argv)

    r = compare(
        load_jsonl(a.baseline),
        load_jsonl(a.current),
        n_permutations=a.permutations,
        alpha=a.alpha,
        novel_threshold=a.novel_threshold,
        max_items=a.max_items,
        top_novel=a.top,
        seed=a.seed,
    )
    print(json.dumps(r.to_dict(), indent=2) if a.json else format_report(r))
    return 1 if (a.fail_on_drift and r.drifted) else 0


if __name__ == "__main__":
    sys.exit(main())
