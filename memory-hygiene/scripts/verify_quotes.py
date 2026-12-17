"""引用照合エンジン共通モジュール (verify_quotes.py)

表記ゆれ吸収・引用抽出・frontmatter解析・T1/T2/T3 引用照合エンジンを提供する。
Python標準ライブラリのみ使用。
"""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple
import unicodedata

# 判定閾値（汎用的な根拠に基づく設定）
FUZZY_PASS_THRESHOLD = 0.72    # 局所マルチセットN-gram包含率の生存閾値
FUZZY_BORDER_THRESHOLD = 0.45  # 境界域（判定保留）の下限閾値
ANCHOR_PASS_THRESHOLD = 0.60   # 局所ウィンドウ内の数値・日付アンカー一致率閾値
NGRAM_N = 4
MIN_QUOTE_LEN = 4

# 正規化時に無視する記号・区切り文字（表記ゆれ・改行またぎ・Markdown装飾吸収用）
_DROP_CHARS = set(
    " \t\r\n\u3000"
    "、。，．,.・:：;；!！?？/／\\|"
    "()（）[]［］{}｛｝<>＜＞"
    "「」『』\"'‘’“”`*_~"
    "〜～−–—―-"
)


def _norm_char(ch: str) -> str:
    """1文字をNFKC正規化・小文字化し、無視対象記号を除いた文字列を返す。"""
    s = unicodedata.normalize("NFKC", ch).lower()
    out = []
    for c in s:
        if c in _DROP_CHARS:
            continue
        out.append(c)
    return "".join(out)


def normalize_for_match(text: str) -> str:
    """表記ゆれ（全角半角・空白・改行・句読点・Markdown記号）を吸収した文字列を返す。"""
    return "".join(_norm_char(ch) for ch in text)


def normalize_with_pos(text: str) -> Tuple[str, List[int]]:
    """正規化文字列と、各文字に対応する元テキストのインデックス配列を返す。"""
    chars: List[str] = []
    pos_map: List[int] = []
    for idx, ch in enumerate(text):
        nc = _norm_char(ch)
        for c in nc:
            chars.append(c)
            pos_map.append(idx)
    return "".join(chars), pos_map


def build_line_starts(text: str) -> List[int]:
    """各行の先頭オフセット配列を構築する（1始まりの行番号逆引き用）。"""
    starts = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def offset_to_line(offset: int, line_starts: List[int]) -> int:
    """テキストオフセットを1始まりの行番号に変換する。"""
    return bisect.bisect_right(line_starts, offset)


def extract_quotes(text: str) -> List[str]:
    """ネスト対応で「…」『…』`…`"…"から引用文を抽出する（外側スパン優先）。"""
    spans: List[Tuple[int, int, str]] = []

    for open_ch, close_ch in [("「", "」"), ("『", "』")]:
        depth = 0
        start = -1
        for i, ch in enumerate(text):
            if ch == open_ch:
                if depth == 0:
                    start = i + 1
                depth += 1
            elif ch == close_ch and depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    spans.append((start - 1, i + 1, text[start:i]))
                    start = -1

    for pat in (r"`([^`]+)`", r'"([^"]+)"'):
        for m in re.finditer(pat, text):
            s, e, inner = m.start(), m.end(), m.group(1)
            if any(os_ <= s and e <= oe for os_, oe, _ in spans):
                continue
            spans.append((s, e, inner))

    spans.sort(key=lambda x: x[0])
    quotes: List[str] = []
    for _, _, q in spans:
        q_stripped = q.strip()
        if len(q_stripped) >= MIN_QUOTE_LEN and q_stripped not in quotes:
            quotes.append(q_stripped)
    return quotes


def extract_frontmatter_spec(location: str) -> Optional[Tuple[str, str]]:
    """該当箇所が frontmatter の key: value を指定している場合に (key, value) を返す。"""
    if "frontmatter" not in location.lower():
        return None
    m = re.search(r"([A-Za-z0-9_-]+)\s*:\s*[\"']?([^\"'`\s/」]+)", location)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def parse_yaml_frontmatter(body: str) -> Optional[Dict[str, str]]:
    """ファイル先頭の YAML frontmatter (--- ... ---) から key: value を簡易抽出する。"""
    m = re.match(r"\A---\s*\r?\n(.*?)\r?\n---(?:\s*\r?\n|\Z)", body, re.DOTALL)
    if not m:
        return None
    result: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        kv = re.match(r"^\s*([A-Za-z0-9_-]+)\s*:\s*(.*?)\s*$", line)
        if kv:
            val = kv.group(2).strip().strip("\"'")
            result[kv.group(1).strip()] = val
    return result


@dataclass
class QuoteEvidence:
    quote: str
    verdict: str  # "現存(Exact)" | "現存(Norm)" | "現存(Fuzzy)" | "判定保留" | "消失"
    t1_exact: bool
    t1_norm: bool
    t2_score: float
    t3_hit: int
    t3_total: int
    best_line: Optional[int] = None
    best_snippet: str = ""


def _ngrams(s: str, n: int) -> Counter:
    if not s:
        return Counter()
    k = min(n, len(s))
    return Counter(s[i : i + k] for i in range(len(s) - k + 1))


def extract_numeric_anchors(text: str) -> List[str]:
    """引用文から日付・Step番号・固有数値トークンを抽出する。"""
    s = unicodedata.normalize("NFKC", text).lower()
    pat = re.compile(
        r"\d{4}-\d{2}-\d{2}"
        r"|\b\d{1,2}/\d{1,2}\b"
        r"|step\s*\d+(?:\.\d+)?"
        r"|\d{1,3}(?:,\d{3})+"
        r"|\d{2,}"
    )
    anchors: List[str] = []
    for m in pat.finditer(s):
        tok = re.sub(r"[\s,]+", "", m.group(0))
        if tok not in anchors:
            anchors.append(tok)
    return anchors


def _best_local_window(
    q_norm: str, body_norm: str, pos_map: List[int], body: str, line_starts: List[int]
) -> Tuple[float, Optional[int], str]:
    """局所スライディングウィンドウでマルチセットN-gram包含率の最大値を求める。"""
    if not q_norm or not body_norm:
        return 0.0, None, ""
    k = min(NGRAM_N, len(q_norm))
    q_cnt = _ngrams(q_norm, k)
    q_total = sum(q_cnt.values())
    if q_total == 0:
        return 0.0, None, ""

    win_len = max(int(len(q_norm) * 1.8), 200)
    step = max(20, min(50, max(1, len(q_norm) // 3)))
    best_score = 0.0
    best_range = (0, min(len(body_norm), win_len))

    if len(body_norm) <= win_len:
        starts = [0]
    else:
        starts = list(range(0, len(body_norm) - win_len + 1, step))
        if starts[-1] != len(body_norm) - win_len:
            starts.append(len(body_norm) - win_len)

    for st in starts:
        ed = min(len(body_norm), st + win_len)
        w_cnt = _ngrams(body_norm[st:ed], k)
        overlap = sum((q_cnt & w_cnt).values())
        score = overlap / q_total
        if score > best_score:
            best_score = score
            best_range = (st, ed)

    if best_score <= 0.0:
        return 0.0, None, ""
    orig_start = pos_map[best_range[0]]
    orig_end = pos_map[best_range[1] - 1] + 1
    best_line = offset_to_line(orig_start, line_starts)
    snippet = body[orig_start:orig_end]
    return best_score, best_line, snippet


def eval_quote(
    quote: str,
    body: str,
    body_norm: str,
    pos_map: List[int],
    line_starts: List[int],
) -> QuoteEvidence:
    """1件の引用に対し T1(Exact/Norm)・T2(局所N-gram)・T3(数値/日付アンカー) を実行する。"""
    anchors = extract_numeric_anchors(quote)
    t1_exact = quote in body
    if t1_exact:
        pos = body.find(quote)
        ln = offset_to_line(pos, line_starts)
        return QuoteEvidence(quote, "現存(Exact)", True, True, 1.0, len(anchors), len(anchors), ln, "")

    q_norm = normalize_for_match(quote)
    t1_norm = bool(q_norm) and (q_norm in body_norm)
    if t1_norm:
        idx = body_norm.find(q_norm)
        ln = offset_to_line(pos_map[idx], line_starts)
        return QuoteEvidence(quote, "現存(Norm)", False, True, 1.0, len(anchors), len(anchors), ln, "")

    t2_score, best_line, snippet = _best_local_window(q_norm, body_norm, pos_map, body, line_starts)
    snip_clean = re.sub(r"[\s,]+", "", unicodedata.normalize("NFKC", snippet).lower())
    t3_hit = sum(1 for a in anchors if a in snip_clean)
    t3_total = len(anchors)
    t3_ratio = (t3_hit / t3_total) if t3_total > 0 else 1.0

    if t2_score >= FUZZY_PASS_THRESHOLD and t3_ratio >= ANCHOR_PASS_THRESHOLD:
        verdict = "現存(Fuzzy)"
    elif t2_score >= FUZZY_BORDER_THRESHOLD and (t3_total == 0 or t3_hit > 0):
        verdict = "判定保留"
    else:
        verdict = "消失"

    short_snip = re.sub(r"\s+", " ", snippet).strip()[:100]
    return QuoteEvidence(quote, verdict, False, False, t2_score, t3_hit, t3_total, best_line, short_snip)
