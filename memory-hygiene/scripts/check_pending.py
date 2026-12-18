#!/usr/bin/env python3
"""派生層ゾンビの pending verification チェッカー (check_pending.py)

open_findings.md 形式の所見台帳から「## Pending verification」セクションを読み取り、
派生ファイル内のフレーズ消滅/出現を機械判定する。Python標準ライブラリのみ使用。

終了コードの契約: 1 は「台帳自体が読めない」場合のみ返す。エントリ単位の判定不能は
verdict "error" として JSON の summary.error 件数で報告するので、定期実行などの
呼び出し側は終了コードだけでなく summary の件数を必ず確認すること。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date
import json
import os
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from md_comments import strip_html_comments  # noqa: E402

_SECTION_RE = re.compile(r"^##\s+Pending verification\s*$")
_HEADING_RE = re.compile(r"^##\s+")
_BULLET_RE = re.compile(r"^-\s+(.*)$")
_HEADER_STATUS_RE = re.compile(r"^(?:\[([^\]]+)\]|(.+?))\s+status\s*:\s*(.+?)\s*$")
_KV_RE = re.compile(r"^\s+([A-Za-z0-9_-]+)\s*:\s*(.*?)\s*$")


@dataclass
class PendingEntry:
    title: str
    status: str
    header_line_idx: int
    fields: Dict[str, str] = field(default_factory=dict)
    status_line_idx: Optional[int] = None


def parse_pending_section(lines: List[str]) -> List[PendingEntry]:
    """## Pending verification セクションから箇条書きエントリを抽出する。

    HTML コメント（<!-- ... -->）内は書式例として解釈しない。コメント区間
    だけを除去して行番号を保持するため、見出し・実エントリ行の末尾コメントや、
    コードスパン内の `<!--` で実エントリを取りこぼさない
    （md_comments.strip_html_comments）。
    """
    in_section = False
    entries: List[PendingEntry] = []
    current: Optional[PendingEntry] = None

    joined = "".join(l if l.endswith("\n") else l + "\n" for l in lines)
    stripped_lines = strip_html_comments(joined).split("\n")
    for idx, raw_line in enumerate(stripped_lines):
        line = raw_line.rstrip("\r")
        if not in_section:
            if _SECTION_RE.match(line):
                in_section = True
            continue

        if _HEADING_RE.match(line):
            break

        m_bullet = _BULLET_RE.match(line)
        if m_bullet:
            if current is not None:
                entries.append(current)
            rest = m_bullet.group(1).strip()
            m_hdr = _HEADER_STATUS_RE.match(rest)
            if m_hdr:
                title = (m_hdr.group(1) or m_hdr.group(2) or "").strip()
                status = m_hdr.group(3).strip()
            else:
                title = rest.strip("[] ")
                status = ""
            current = PendingEntry(title=title, status=status, header_line_idx=idx, status_line_idx=idx if status else None)
            continue

        if current is not None:
            m_kv = _KV_RE.match(line)
            if m_kv:
                key = m_kv.group(1).strip()
                val = m_kv.group(2).strip()
                if key == "status" and not current.status:
                    current.status = val
                    current.status_line_idx = idx
                else:
                    current.fields[key] = val
            elif line.strip() == "":
                continue
            elif not line.startswith((" ", "\t")):
                entries.append(current)
                current = None

    if current is not None:
        entries.append(current)
    return entries


def _resolve_target(target_raw: str, base_dir: Optional[str] = None) -> str:
    expanded = os.path.expanduser(target_raw)
    if os.path.isabs(expanded):
        return os.path.realpath(expanded)
    if base_dir:
        return os.path.realpath(os.path.join(base_dir, expanded))
    return os.path.realpath(expanded)


def _contains(haystack: str, needle: str) -> bool:
    """生文字列一致に加え、空白・改行を正規化した一致も許す（派生文書の折り返しゆれ対策）。"""
    if needle in haystack:
        return True
    squash = lambda s: re.sub(r"\s+", " ", s)
    return squash(needle) in squash(haystack)


def _evaluate_entry(
    entry: PendingEntry, today: date, base_dir: Optional[str] = None
) -> Dict[str, Any]:
    """1件の pending_verification エントリを判定する。"""
    target_raw = entry.fields.get("target", "")
    expect_absent = entry.fields.get("expect_absent")
    expect_present = entry.fields.get("expect_present")
    expires_raw = entry.fields.get("expires", "")

    base: Dict[str, Any] = {
        "title": entry.title,
        "target": target_raw,
        "expires": expires_raw or None,
        "expect_absent": expect_absent,
        "expect_present": expect_present,
    }

    if not target_raw:
        return {**base, "verdict": "error", "hit": None, "detail": "missing target field"}
    if expect_absent is None and expect_present is None:
        return {**base, "verdict": "error", "hit": None, "detail": "missing expect_absent/expect_present"}

    try:
        expires_date = date.fromisoformat(expires_raw)
    except ValueError:
        return {**base, "verdict": "error", "hit": None, "detail": f"invalid expires date: {expires_raw!r}"}

    target_path = _resolve_target(target_raw, base_dir)
    try:
        with open(target_path, "r", encoding="utf-8") as f:
            content = f.read()
    except (OSError, UnicodeDecodeError) as e:
        return {**base, "verdict": "error", "hit": None, "detail": f"failed to read target: {e}"}

    absent_hit = _contains(content, expect_absent) if expect_absent is not None else None
    present_hit = _contains(content, expect_present) if expect_present is not None else None

    absent_ok = (not absent_hit) if absent_hit is not None else True
    present_ok = bool(present_hit) if present_hit is not None else True
    hit = absent_hit if expect_absent is not None else present_hit

    if absent_ok and present_ok:
        verdict = "verified_gone"
        detail = "condition satisfied"
    elif today <= expires_date:
        verdict = "still_pending"
        detail = f"pending until {expires_date.isoformat()}"
    else:
        verdict = "zombie_alert"
        detail = f"expired on {expires_date.isoformat()}"

    return {
        **base,
        "resolved_target": target_path,
        "verdict": verdict,
        "hit": hit,
        "detail": detail,
    }


def _atomic_write_text(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".pending_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _rewrite_statuses(lines: List[str], updates: Dict[int, str]) -> str:
    """指定行の status: pending_verification を新しいステータスへ書き換える。"""
    new_lines = list(lines)
    for idx, new_status in updates.items():
        new_lines[idx] = re.sub(
            r"(status\s*:\s*)pending_verification\b",
            rf"\g<1>{new_status}",
            new_lines[idx],
            count=1,
        )
    return "".join(new_lines)


def check_pending_ledger(
    ledger_path: str,
    today: Optional[date] = None,
    mark: bool = False,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """台帳ファイルを検証し、結果辞書を返す。台帳が読めない場合は OSError/UnicodeDecodeError を送出。"""
    ref_today = today or date.today()
    resolved_ledger = os.path.realpath(os.path.expanduser(ledger_path))
    effective_base = base_dir if base_dir is not None else os.path.dirname(resolved_ledger)
    with open(resolved_ledger, "r", encoding="utf-8") as f:
        lines = f.readlines()

    entries = parse_pending_section(lines)
    pending_entries = [e for e in entries if e.status == "pending_verification"]

    results: List[Dict[str, Any]] = []
    updates: Dict[int, str] = {}
    counts = {"verified_gone": 0, "still_pending": 0, "zombie_alert": 0, "error": 0}

    for entry in pending_entries:
        res = _evaluate_entry(entry, ref_today, base_dir=effective_base)
        results.append(res)
        verdict = res["verdict"]
        counts[verdict] += 1
        if mark:
            new_status = None
            if verdict == "verified_gone":
                new_status = f"verified_closed ({ref_today.isoformat()})"
            elif verdict == "zombie_alert":
                new_status = "zombie_alert"
            if new_status is not None:
                target_idx = entry.status_line_idx if entry.status_line_idx is not None else entry.header_line_idx
                if re.search(r"status\s*:\s*pending_verification\b", lines[target_idx]):
                    updates[target_idx] = new_status
                else:
                    res["mark"] = "failed: status line not rewritable"

    if mark and updates:
        _atomic_write_text(resolved_ledger, _rewrite_statuses(lines, updates))

    return {
        "ledger": ledger_path,
        "today": ref_today.isoformat(),
        "marked": bool(mark and updates),
        "summary": {"total": len(results), **counts},
        "results": results,
    }


def format_human_summary(report: Dict[str, Any]) -> str:
    s = report["summary"]
    out = [
        f"=== Pending Verification Summary ({report['today']}) ===",
        f"Total: {s['total']} | verified_gone: {s['verified_gone']} | "
        f"still_pending: {s['still_pending']} | zombie_alert: {s['zombie_alert']} | error: {s['error']}",
    ]
    for r in report["results"]:
        line = (
            f"- [{r['verdict']}] {r['title']} | target={r['target']} | "
            f"hit={r['hit']} | expires={r['expires']} ({r['detail']})"
        )
        if "mark" in r:
            line += f" | mark={r['mark']}"
        out.append(line)
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="派生層ゾンビ pending verification チェッカー")
    parser.add_argument("ledger", nargs="?", help="open_findings.md 形式の所見台帳パス")
    parser.add_argument("--mark", action="store_true", help="台帳の status を検証結果に応じて書き換える")
    parser.add_argument("--today", help="基準日 (YYYY-MM-DD、省略時は今日)")
    parser.add_argument("--base-dir", default=None, help="相対 target パスの基準ディレクトリ（既定: 台帳の親ディレクトリ）")
    parser.add_argument("--json", action="store_true", help="JSON のみ標準出力へ出す")
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    if not args.ledger:
        parser.print_help()
        return 0

    if args.today:
        try:
            ref_today = date.fromisoformat(args.today)
        except ValueError:
            print(json.dumps({"error": f"invalid --today date: {args.today!r}"}, ensure_ascii=False), file=sys.stderr)
            return 2
    else:
        ref_today = date.today()
    try:
        report = check_pending_ledger(args.ledger, today=ref_today, mark=args.mark, base_dir=args.base_dir)
    except (OSError, UnicodeDecodeError) as e:
        print(json.dumps({"error": f"failed to process ledger: {e}"}, ensure_ascii=False), file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_human_summary(report))
        print()
        print(json.dumps(report, ensure_ascii=False, indent=2))
    # 終了コード契約: 1 は「台帳自体が読めない」場合のみ。エントリ単位の error は
    # JSON の summary.error 件数で報告し、呼び出し側がそれを読んで判断する。
    return 0


if __name__ == "__main__":
    sys.exit(main())
