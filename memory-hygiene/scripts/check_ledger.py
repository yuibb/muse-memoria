#!/usr/bin/env python3
"""資産台帳のスキル区分と実在ディレクトリの差分を出す（読み取り専用）。

Python標準ライブラリのみ使用。
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import List, Optional


def check_ledger(ledger_path: str, skills_dir: str, heading: str = "カスタムスキル") -> List[str]:
    if not os.path.isfile(ledger_path):
        return [f"ERROR: 台帳ファイルが存在しません: {ledger_path}"]
    with open(ledger_path, encoding="utf-8") as f:
        text = f.read()
    pat = re.compile(rf"##\s+{re.escape(heading)}（(\d+)件）(.*?)(?=\n## |\Z)", re.S)
    m = pat.search(text)
    if not m:
        return [f"ERROR: 見出し '## {heading}（N件）' が台帳に見つかりません: {ledger_path}"]

    header_n = int(m.group(1))
    rows = re.findall(r"^\| ([^|]+?) \|", m.group(2), re.M)
    ledger_names = sorted(
        r.strip() for r in rows
        if r.strip() and r.strip() != "名前" and not set(r.strip()) <= {"-", ":"}
    )
    if not os.path.isdir(skills_dir):
        return [f"ERROR: skills_dir が存在しません: {skills_dir}"]
    disk_names = sorted(
        d for d in os.listdir(skills_dir)
        if os.path.isdir(os.path.join(skills_dir, d)) and not d.startswith(".")
    )

    diffs: List[str] = []
    if header_n != len(ledger_names):
        diffs.append(f"見出し件数 {header_n} != 台帳の行数 {len(ledger_names)}")
    for n in disk_names:
        if n not in ledger_names:
            diffs.append(f"台帳に未登録: {n}（実在）")
    for n in ledger_names:
        if n not in disk_names:
            diffs.append(f"実在しない行: {n}（台帳のみ）")
    return diffs


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="資産台帳と実在スキルディレクトリの差分チェッカー")
    parser.add_argument("--ledger", default=os.environ.get("ASSET_LEDGER_PATH"), help="資産台帳 (asset-ledger.md) のパス")
    parser.add_argument("--skills-dir", default=os.environ.get("SKILLS_DIR_PATH"), help="スキルディレクトリ群の親パス")
    parser.add_argument("--heading", default="カスタムスキル", help="照合対象の見出し名（既定: カスタムスキル）")
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    if not args.ledger or not args.skills_dir:
        parser.error("--ledger と --skills-dir を指定するか環境変数 ASSET_LEDGER_PATH / SKILLS_DIR_PATH を設定してください")

    diffs = check_ledger(args.ledger, args.skills_dir, heading=args.heading)
    if diffs:
        print("\n".join(diffs))
        return 1
    disk_cnt = len([
        d for d in os.listdir(args.skills_dir)
        if os.path.isdir(os.path.join(args.skills_dir, d)) and not d.startswith(".")
    ])
    print(f"OK: スキル {disk_cnt} 件、台帳と実在が一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
