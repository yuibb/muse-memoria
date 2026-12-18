#!/usr/bin/env python3
"""Markdown の HTML コメント除去ユーティリティ (md_comments.py)

台帳・候補キューの書式例は HTML コメント (<!-- ... -->) の中に置かれる。
パーサがそれを実エントリとして解釈しないよう、コメント区間だけを取り除く。

契約:
- 改行はすべて保持する（除去後の行番号が元ファイルと一致する）。
- 行の途中にあるコメント（見出し・実エントリ行の末尾メモ等）は、その区間
  だけを除去し、同じ行の残りは残す。
- インラインコード (`...`) とコードフェンス (``` / ~~~) の中の
  `<!--` はコメント開始とみなさない（引用文中の文字列を守るため）。
- 閉じ忘れコメントは Markdown の意味どおり、次に現れる --> まで
  （無ければ末尾まで）をコメントとして扱う。

Python 標準ライブラリのみで動作する。
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _match_fence_open(line: str) -> Optional[str]:
    """コードフェンスの開始行ならマーカー文字列を返す（CommonMark 準拠）。"""
    m = _FENCE_RE.match(line)
    if not m:
        return None
    marker, rest = m.group(1), m.group(2)
    # バッククォートフェンスは情報文字列（マーカー以降の同行）に ` を含めない
    if marker[0] == "`" and "`" in rest:
        return None
    return marker


def _is_fence_close(line: str, fence_marker: str) -> bool:
    """コードフェンスの終了行かを判定する（同種・同長以上・後続は空白のみ）。"""
    m = _FENCE_RE.match(line)
    if not m:
        return False
    marker, rest = m.group(1), m.group(2)
    if marker[0] != fence_marker[0] or len(marker) < len(fence_marker):
        return False
    return rest.strip(" \t\r") == ""


def _find_closing_backticks(segment: str, start: int, tick_len: int) -> int:
    """start 以降で、ちょうど tick_len 個連続するバッククォート列の開始位置を返す。無ければ -1。"""
    n = len(segment)
    k = start
    while k < n:
        if segment[k] == "`":
            m = k
            while m < n and segment[m] == "`":
                m += 1
            if m - k == tick_len:
                return k
            k = m
        else:
            k += 1
    return -1


def _strip_segment(segment: str) -> Tuple[str, bool]:
    """1 行分（コメント外から始まる断片）のコメントを除去する。

    戻り値は (除去後の文字列, 行末時点でコメント内に入っているか)。
    インラインコードスパンの中はそのまま残す。
    """
    out: List[str] = []
    i = 0
    n = len(segment)
    while i < n:
        if segment[i] == "\\" and i + 1 < n and segment[i + 1] in ("\\", "`"):
            # コメント外・コードスパン外のエスケープ（\\ や \`）はそのまま消費する
            out.append(segment[i:i + 2])
            i += 2
            continue
        if segment[i] == "`":
            # バッククォートの連続を数え、ちょうど同長の連続で閉じるコードスパンを探す
            j = i
            while j < n and segment[j] == "`":
                j += 1
            tick_len = j - i
            close = _find_closing_backticks(segment, j, tick_len)
            if close == -1:
                # 閉じないバッククォート列だけを通常文字として消費し、同行の走査を継続する
                out.append(segment[i:j])
                i = j
                continue
            out.append(segment[i:close + tick_len])
            i = close + tick_len
            continue
        if segment.startswith("<!--", i):
            if segment.startswith("<!-->", i):
                i += 5
                continue
            if segment.startswith("<!--->", i):
                i += 6
                continue
            close = segment.find("-->", i + 4)
            if close == -1:
                return "".join(out), True
            i = close + 3
            continue
        out.append(segment[i])
        i += 1
    return "".join(out), False


def strip_html_comments(text: str) -> str:
    """HTML コメント区間を除去し、改行（行番号）を保持したテキストを返す。"""
    out_lines: List[str] = []
    in_comment = False
    fence_marker: Optional[str] = None

    for line in text.split("\n"):
        if fence_marker is not None:
            out_lines.append(line)
            if _is_fence_close(line, fence_marker):
                fence_marker = None
            continue
        if in_comment:
            close = line.find("-->")
            if close == -1:
                out_lines.append("")
                continue
            in_comment = False
            rest, in_comment = _strip_segment(line[close + 3:])
            out_lines.append(rest)
            continue
        opened = _match_fence_open(line)
        if opened is not None:
            fence_marker = opened
            out_lines.append(line)
            continue
        stripped, in_comment = _strip_segment(line)
        out_lines.append(stripped)

    return "\n".join(out_lines)
