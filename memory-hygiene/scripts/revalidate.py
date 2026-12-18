#!/usr/bin/env python3
"""出口再検証（S2）チェッカー (revalidate.py)

Python標準ライブラリのみで動作する。
candidates.md の承認待ち（および未提案）候補について、該当箇所フィールドの
引用文・frontmatter指定を対象ファイルと多角的に照合し、
同定情報・判定証跡・暫定判定（生存／対象消失の疑い／判定保留）を出力する。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from md_comments import strip_html_comments  # noqa: E402
from verify_quotes import (  # noqa: E402
    QuoteEvidence,
    build_line_starts,
    eval_quote,
    extract_frontmatter_spec,
    extract_quotes,
    normalize_with_pos,
    parse_yaml_frontmatter,
)


@dataclass
class Candidate:
    index: int
    section: str
    date: str
    path: str
    location: str
    category: str
    detail: str
    raw_line: str


def split_sections(md_text: str) -> Dict[str, str]:
    """candidates.md を ## 見出し単位の辞書に分割する。

    HTML コメント（<!-- ... -->）内は書式例として解釈しないため、先に除去する。
    除去は改行を保持し、コードスパン／フェンス内の `<!--` は対象にしない
    （md_comments.strip_html_comments）。
    """
    md_text = strip_html_comments(md_text)
    sections: Dict[str, str] = {}
    current = "_root"
    buf: List[str] = []
    for line in md_text.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            sections[current] = "\n".join(buf)
            current = m.group(1)
            buf = []
        else:
            buf.append(line)
    sections[current] = "\n".join(buf)
    return sections


def parse_candidate_line(line: str, section: str, index: int) -> Candidate:
    """候補行 `- [ ] (YYYY-MM-DD検出) <path> / <loc> / <cat> / <detail>` を分解する。"""
    m = re.match(r"^- \[ \]\s*\((\d{4}-\d{2}-\d{2})検出\)\s*(\S+)\s+/\s+(.*)$", line)
    if not m:
        return Candidate(index, section, "?", "?", line[:80], "?", "", line)
    date, path, rest = m.group(1), m.group(2), m.group(3)
    parts = [p.strip() for p in rest.split(" / ", 2)]
    location = parts[0] if len(parts) >= 1 else ""
    category = parts[1] if len(parts) >= 2 else "?"
    detail = parts[2] if len(parts) >= 3 else ""
    return Candidate(index, section, date, path, location, category, detail, line)


def collect_candidates(
    sections: Dict[str, str], target_mode: str = "pending"
) -> List[Candidate]:
    """対象セクションから `- [ ]` 候補行を収集する。"""
    target_keys: List[str] = []
    for key in sections:
        if target_mode == "pending" and "承認待ち" in key:
            target_keys.append(key)
        elif target_mode == "all-active" and ("未提案" in key or "承認待ち" in key):
            target_keys.append(key)
    if not target_keys and "_root" in sections and len(sections) == 1:
        target_keys = ["_root"]
    elif not target_keys and len(sections) > 1:
        print("WARNING: 対象セクション（未提案／承認待ち）が見つからないため 0 件として処理します", file=sys.stderr)

    cands: List[Candidate] = []
    idx = 1
    for key in target_keys:
        for line in sections[key].splitlines():
            if line.startswith("- [ ]"):
                cands.append(parse_candidate_line(line, key, idx))
                idx += 1
    return cands


@dataclass
class CandidateResult:
    cand: Candidate
    verdict: str  # "生存" | "対象消失の疑い" | "判定保留"
    reason: str
    fm_note: Optional[str] = None
    quote_evidences: List[QuoteEvidence] = field(default_factory=list)
    ref_notes: List[str] = field(default_factory=list)


def resolve_target_path(raw_path: str, home_dir: Optional[str] = None) -> str:
    """候補行のパス（~/... や相対パス、絶対パス）を実パスへ解決する。"""
    if raw_path.startswith("~/") or raw_path == "~":
        base = home_dir if home_dir else os.path.expanduser("~")
        return os.path.join(base, raw_path[2:]) if raw_path.startswith("~/") else base
    if raw_path.startswith("/"):
        return raw_path
    base = home_dir if home_dir else os.path.expanduser("~")
    return os.path.join(base, raw_path)


def check_references(cand: Candidate, sections: Dict[str, str]) -> List[str]:
    """候補行内の別候補参照（YYYY-MM-DD検出）のキュー内ステータスを調べる。"""
    notes: List[str] = []
    seen = set()
    for ref in re.findall(r"(\d{4}-\d{2}-\d{2})検出", cand.raw_line):
        if ref == cand.date or ref in seen:
            continue
        seen.add(ref)
        token = f"({ref}検出)"
        found_in = [sec for sec, txt in sections.items() if token in txt]
        if not found_in:
            notes.append(f"参照 {ref}検出 -> キュー不在(統合/置換済みの経緯記述かも要確認)")
        else:
            notes.append(f"参照 {ref}検出 -> 現存({', '.join(found_in)})")
    return notes


def evaluate_candidate(
    cand: Candidate,
    sections: Dict[str, str],
    file_cache: Dict[str, Optional[Tuple[str, str, List[int], List[int]]]],
    home_dir: Optional[str] = None,
) -> CandidateResult:
    """1候補を評価し、暫定判定と証跡を返す。"""
    ref_notes = check_references(cand, sections)
    full_path = resolve_target_path(cand.path, home_dir)

    if full_path not in file_cache:
        if os.path.isfile(full_path):
            with open(full_path, encoding="utf-8") as f:
                body = f.read()
            body_norm, pos_map = normalize_with_pos(body)
            line_starts = build_line_starts(body)
            file_cache[full_path] = (body, body_norm, pos_map, line_starts)
        else:
            file_cache[full_path] = None

    cached = file_cache[full_path]
    if cached is None:
        return CandidateResult(
            cand, "対象消失の疑い", f"対象ファイル不在 ({full_path})", ref_notes=ref_notes
        )
    body, body_norm, pos_map, line_starts = cached

    fm_spec = extract_frontmatter_spec(cand.location)
    if fm_spec:
        key, expected = fm_spec
        fm_map = parse_yaml_frontmatter(body)
        if fm_map is None:
            return CandidateResult(
                cand, "対象消失の疑い", "frontmatter自体が不在", fm_note=f"FM {key}: 期待={expected}, 実際=なし", ref_notes=ref_notes
            )
        actual = fm_map.get(key)
        if actual == expected:
            return CandidateResult(
                cand, "生存", f"FM一致 ({key}={actual})", fm_note=f"FM {key}: 期待={expected} == 実際={actual}", ref_notes=ref_notes
            )
        return CandidateResult(
            cand, "対象消失の疑い", f"FM値変更 ({key}: {expected} -> {actual})", fm_note=f"FM {key}: 期待={expected} != 実際={actual}", ref_notes=ref_notes
        )

    quotes = extract_quotes(cand.location)
    if not quotes:
        return CandidateResult(
            cand, "判定保留", "該当箇所フィールドに機械抽出可能な引用なし(手動確認要)", ref_notes=ref_notes
        )

    evidences = [eval_quote(q, body, body_norm, pos_map, line_starts) for q in quotes]
    alive_cnt = sum(1 for e in evidences if e.verdict.startswith("現存"))
    border_cnt = sum(1 for e in evidences if e.verdict == "判定保留")
    total = len(evidences)

    if alive_cnt == total:
        return CandidateResult(cand, "生存", f"引用{total}件すべて現存", quote_evidences=evidences, ref_notes=ref_notes)
    if alive_cnt > 0:
        return CandidateResult(
            cand, "判定保留",
            f"引用{total}件中{alive_cnt}件現存・残りは消失または境界域（一部消失の疑い、要手動突き合わせ）",
            quote_evidences=evidences, ref_notes=ref_notes,
        )
    if border_cnt > 0:
        return CandidateResult(
            cand, "判定保留", f"引用{total}件中 現存0件・境界域{border_cnt}件(要手動突き合わせ)", quote_evidences=evidences, ref_notes=ref_notes
        )
    return CandidateResult(
        cand, "対象消失の疑い", f"引用{total}件すべて消失(T1不一致・T2低類似)", quote_evidences=evidences, ref_notes=ref_notes
    )


def _short(text: str, limit: int = 64) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s if len(s) <= limit else s[: limit - 1] + "…"


def format_report(results: List[CandidateResult]) -> str:
    """全候補の同定情報・証跡・暫定判定を人間が取り違えない形式で整形する。"""
    lines: List[str] = []
    lines.append(f"=== S2 出口再検証レポート（対象 {len(results)} 件） ===")
    lines.append("")

    for r in results:
        c = r.cand
        tag = {"生存": "[生存]", "対象消失の疑い": "[★対象消失の疑い]", "判定保留": "[?判定保留]"}[r.verdict]
        lines.append(f"#{c.index:02d} {tag} ({c.date}検出) {c.path} [{c.category}]")
        lines.append(f"    該当箇所: {_short(c.location, 72)}")
        lines.append(f"    総合理由: {r.reason}")
        if r.fm_note:
            lines.append(f"    証跡[FM]: {r.fm_note}")
        for qi, ev in enumerate(r.quote_evidences, 1):
            t1_str = "Exact" if ev.t1_exact else ("Norm" if ev.t1_norm else "Miss")
            t3_str = f"{ev.t3_hit}/{ev.t3_total}" if ev.t3_total > 0 else "N/A"
            ln_str = f"L{ev.best_line}" if ev.best_line else "-"
            lines.append(
                f"    証跡[Q{qi}] {ev.verdict} | T1:{t1_str} T2:{ev.t2_score:.2f}({ln_str}) T3:{t3_str} | 「{_short(ev.quote, 46)}」"
            )
            if not ev.verdict.startswith("現存") and ev.best_snippet:
                lines.append(f"            最良近接({ln_str}): {ev.best_snippet}")
        for rn in r.ref_notes:
            lines.append(f"    参考[Ref]: {rn}")
        lines.append("")

    alive = [r for r in results if r.verdict == "生存"]
    missing = [r for r in results if r.verdict == "対象消失の疑い"]
    hold = [r for r in results if r.verdict == "判定保留"]

    lines.append("=== サマリ ===")
    lines.append(f"合計: {len(results)}件 | 生存: {len(alive)}件 | 対象消失の疑い: {len(missing)}件 | 判定保留: {len(hold)}件")
    flagged = missing + hold
    if flagged:
        lines.append("")
        lines.append("=== 要手動突き合わせ一覧（対象消失の疑い＋判定保留: 全行必須確認） ===")
        for r in flagged:
            c = r.cand
            lines.append(f"- #{c.index:02d} [{r.verdict}] ({c.date}検出) {c.path} :: {_short(c.location, 56)}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="メモリお掃除ルーチン S2（出口再検証）チェッカー")
    parser.add_argument("candidates_md", nargs="?", help="candidates.md のパス")
    parser.add_argument(
        "--mode", choices=["pending", "all-active"], default="pending",
        help="対象セクション: pending=承認待ちのみ(既定), all-active=未提案+承認待ち",
    )
    parser.add_argument(
        "--home-dir", default=None,
        help="候補内の相対パス / ~/ パスを展開する基準ディレクトリ（既定: ユーザーホーム）",
    )
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    if not args.candidates_md:
        parser.print_help()
        return 0

    if not os.path.isfile(args.candidates_md):
        print(f"ERROR: ファイルが見つかりません: {args.candidates_md}", file=sys.stderr)
        return 2

    with open(args.candidates_md, encoding="utf-8") as f:
        md_text = f.read()
    sections = split_sections(md_text)
    cands = collect_candidates(sections, target_mode=args.mode)
    file_cache: Dict[str, Optional[Tuple[str, str, List[int], List[int]]]] = {}
    results = [evaluate_candidate(c, sections, file_cache, args.home_dir) for c in cands]
    print(format_report(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
