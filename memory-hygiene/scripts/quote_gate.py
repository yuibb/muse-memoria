#!/usr/bin/env python3
"""メモリ書き込み時の quote 実在ゲート (quote_gate.py)

入力 JSON を検証し、source_type="file" (HARD) は verify_quotes.eval_quote で
引用の実在を照合する。source_type="conversation_summary" (SOFT) は日付必須で
警告付き通過とする。Python標準ライブラリのみ使用。
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import verify_quotes

_PASS_VERDICTS = {
    "現存(Exact)": "T1_Exact",
    "現存(Norm)": "T1_Norm",
    "現存(Fuzzy)": "T2_Fuzzy",
}
_FAIL_VERDICTS = {
    "判定保留": "T2_Borderline",
    "消失": "None",
}


def evaluate_gate(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """ゲート判定を実行し (exit_code, result_dict) を返す。"""
    if not isinstance(payload, dict):
        return 1, {"gate": "ERROR", "passed": False, "reason": "input JSON must be an object"}

    source_type = payload.get("source_type")
    if source_type == "file":
        source_path = payload.get("source_path")
        quote = payload.get("quote")
        if not isinstance(source_path, str) or not source_path.strip():
            return 1, {"gate": "HARD", "passed": False, "reason": "missing required field: source_path"}
        if not isinstance(quote, str) or not quote.strip():
            return 1, {"gate": "HARD", "passed": False, "reason": "missing required field: quote"}

        resolved_path = os.path.realpath(os.path.expanduser(source_path))
        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                body = f.read()
        except (OSError, UnicodeDecodeError) as e:
            return 1, {
                "gate": "HARD",
                "passed": False,
                "source_type": "file",
                "source_path": source_path,
                "reason": f"failed to read source_path: {e}",
            }

        body_norm, pos_map = verify_quotes.normalize_with_pos(body)
        line_starts = verify_quotes.build_line_starts(body)
        ev = verify_quotes.eval_quote(quote, body, body_norm, pos_map, line_starts)
        passed = ev.verdict in _PASS_VERDICTS
        tier = _PASS_VERDICTS.get(ev.verdict) or _FAIL_VERDICTS.get(ev.verdict, "Unknown")
        return (0 if passed else 1), {
            "gate": "HARD",
            "passed": passed,
            "source_type": "file",
            "source_path": source_path,
            "resolved_path": resolved_path,
            "verdict": ev.verdict,
            "tier": tier,
            "hit_line": ev.best_line,
            "t2_score": round(ev.t2_score, 4),
            "t3_hit": ev.t3_hit,
            "t3_total": ev.t3_total,
            "best_snippet": ev.best_snippet,
            "reason": "quote verified in source file" if passed else f"quote not verified ({ev.verdict})",
        }

    if source_type == "conversation_summary":
        date_val = payload.get("date")
        if not isinstance(date_val, str) or not date_val.strip():
            return 1, {"gate": "SOFT", "passed": False, "reason": "missing required field: date"}
        try:
            date.fromisoformat(date_val.strip())
        except ValueError:
            return 1, {"gate": "SOFT", "passed": False, "reason": f"invalid date format (expected YYYY-MM-DD): {date_val!r}"}

        return 0, {
            "gate": "SOFT",
            "passed": True,
            "source_type": "conversation_summary",
            "date": date_val.strip(),
            "warning": "SOFT gate: quote verification skipped for conversation_summary; verify accuracy manually if needed.",
        }

    return 1, {
        "gate": "ERROR",
        "passed": False,
        "reason": f"unsupported source_type: {source_type!r} (expected 'file' or 'conversation_summary')",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="メモリ書き込み時 quote 実在ゲート")
    parser.add_argument("input_json", nargs="?", help="検証対象の JSON ファイルパス")
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    if not args.input_json:
        parser.print_help()
        return 0

    resolved = os.path.realpath(os.path.expanduser(args.input_json))
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        print(json.dumps({"gate": "ERROR", "passed": False, "reason": f"failed to load input JSON: {e}"}, ensure_ascii=False, indent=2))
        return 1

    rc, result = evaluate_gate(payload)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
