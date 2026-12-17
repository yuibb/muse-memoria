#!/usr/bin/env python3
"""Minimal benchmark runner for memory_search.py (Python stdlib only)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import List, Optional, Tuple

BASE = Path(__file__).resolve().parent.parent
SEARCH_SCRIPT = BASE / "scripts" / "memory_search.py"
DEFAULT_QUERIES = Path(__file__).resolve().parent / "queries.jsonl"
HIT_RE = re.compile(r"(?m)^(\d+)\.\s+\[[0-9.]+\]\s+(.+)$")


def run_search(
    query: str,
    top: int = 5,
    include_archived: bool = False,
    root: Optional[str] = None,
    corpus: Optional[str] = None,
    index_dir: Optional[str] = None,
    no_embed: bool = False,
) -> str:
    cmd = [sys.executable, str(SEARCH_SCRIPT)]
    if root:
        cmd.extend(["--root", root])
    if corpus:
        cmd.extend(["--corpus", corpus])
    if index_dir:
        cmd.extend(["--index-dir", index_dir])
    cmd.extend(["search", query, "--top", str(top)])
    if include_archived:
        cmd.append("--include-archived")
    if no_embed:
        cmd.append("--no-embed")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"search failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def parse_results(stdout: str) -> List[Tuple[str, str]]:
    matches = list(HIT_RE.finditer(stdout))
    results = []
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(stdout)
        results.append((m.group(2), stdout[start:end]))
    return results


def check_row(row: dict, results: List[Tuple[str, str]]) -> Tuple[bool, str]:
    frame = row["frame"]
    if frame == "negative":
        forbid = row["forbid_source"]
        hits = [hdr for hdr, _ in results if forbid in hdr]
        return (len(hits) == 0), (f"forbidden source matched: {hits}" if hits else "")
    markers = row["expect_marker"]
    if isinstance(markers, str):
        markers = [markers]
    joined = "\n".join(f"{hdr}\n{body}" for hdr, body in results)
    ok = any(m in joined for m in markers)
    return ok, ("" if ok else f"missing markers {markers}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="memory_search.py ベンチマークランナー")
    ap.add_argument("--queries", default=str(DEFAULT_QUERIES), help="queries.jsonl のパス")
    ap.add_argument("--root", default=None, help="メモリルートディレクトリ")
    ap.add_argument("--corpus", default=None, help="corpus.json のパス")
    ap.add_argument("--index-dir", default=None, help="インデックスディレクトリ")
    ap.add_argument("--no-embed", action="store_true", help="BM25 のみで実行")
    ap.add_argument("--frames", nargs="*", default=None, help="絞り込む frame 名")
    ap.add_argument("--top", type=int, default=5, help="取得件数")
    if argv is None and len(sys.argv) == 1:
        ap.print_help()
        return 0
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in Path(args.queries).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.frames:
        rows = [r for r in rows if r["frame"] in set(args.frames)]

    stats = defaultdict(lambda: [0, 0])
    failures = []
    for row in rows:
        out = run_search(
            row["query"], top=args.top,
            include_archived=(row["frame"] == "archived_recall"),
            root=args.root, corpus=args.corpus, index_dir=args.index_dir, no_embed=args.no_embed,
        )
        res = parse_results(out)
        ok, reason = check_row(row, res)
        f = row["frame"]
        stats[f][1] += 1
        if ok:
            stats[f][0] += 1
        else:
            failures.append((f, row["query"], reason, [h for h, _ in res]))

    print("=== Benchmark Summary ===")
    for f, (passed, total) in stats.items():
        pct = (100.0 * passed / total) if total else 0.0
        print(f"{f}: {passed}/{total} ({pct:.1f}%)")
    if failures:
        print("\n=== Failures ===")
        for f, q, reason, hdrs in failures:
            print(f"[{f}] {q}\n  reason: {reason}\n  top-{args.top}: {hdrs}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
