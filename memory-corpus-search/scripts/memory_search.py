#!/usr/bin/env python3
"""Structured memory search: optional local vector + BM25 (RRF k=60), or BM25-only (stdlib).

Memory Hygiene Principle ("本体が正" / Canonical-First):
  Canonical sources (`canonical`) are the source of truth; ephemeral logs (`ephemeral`)
  are derived records/observations. When similar content competes in default search,
  canonical sources are prioritized via multiplicative authority weighting (`canonical > ephemeral`)
  and deduplication representative selection (`canonical > derived > ephemeral > archived`).
  Non-default authorities (`derived`, `archived`, etc.) are searched via independent
  per-authority paths (Path B) with relevance floors when explicitly requested.

Modes:
  update [--file PATH] [--no-embed] [--dedup {normalized,exact,off}]
  search "query" [--top N] [--type T] [--kind K]
         [--include-authority AUTH] [--include-archived] [--include-derived]
         [--expand] [--no-embed]
  doctor [--stub-embed] [--json]
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

BASE = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_ID = "multilingual-e5-small-onnx"
SCHEMA_VERSION = 2
CHUNKER_VERSION = "3"

TYPE_TO_KIND = {"index": "memory", "archive": "journal", "goal": "goal"}
KIND_TO_TYPE = {v: k for k, v in TYPE_TO_KIND.items()}

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
HEADING_ANY_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
LIST_RE = re.compile(r"^(?:[-*]|\d+\.)\s+")
JA = re.compile(r"[぀-ヿ一-鿿]+")
WORD = re.compile(r"[a-z0-9]+")
LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
MENTION = re.compile(r"(?:~/|workspace/)?(memory/\d{4}-\d{2}-\d{2}\.md|MEMORY\.md|goals/[^\s/]+/GOAL\.md)")
EXPAND_DECAY = 0.7
QUOTED_RE = re.compile(r'"([^"]+)"|「([^」]+)」')
DEFAULT_AUTHORITIES = ("canonical", "ephemeral")
DEFAULT_AUTHORITY_WEIGHTS: Dict[str, float] = {"canonical": 1.25, "ephemeral": 1.0}
DEFAULT_DEDUP_MODE = "normalized"
DEFAULT_RESERVE_K = 2
DEFAULT_RESERVE_BG_MARGIN = 0.03
DEFAULT_RESERVE_BG_SCOPE = "lang_matched"
DEFAULT_RESERVE_BG_SHORTAGE = "fallback_all"
DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE = 0.78
MIN_CROSS_LANG_FLOOR_DENSE = 0.76
VALID_RESERVE_BG_SCOPES = ("lang_matched", "all")
VALID_RESERVE_BG_SHORTAGES = ("fallback_all", "high_floor_only")
DEFAULT_RESERVE_GATE = "dense"
VALID_RESERVE_GATES = ("dense", "cross_encoder")
DEFAULT_RESERVE_CE_THRESHOLD_LOGIT = 0.5
DEFAULT_RESERVE_CE_MAX_CANDIDATES_PER_LAYER = 4
DEFAULT_RESERVE_CE_MAX_CANDIDATES_TOTAL = 12
DEFAULT_RESERVE_MIN_NET_BODY_CHARS = 15
CE_ONNX_REL_PATH = "onnx/model_quantized.onnx"
CE_TOKENIZER_REL_PATH = "tokenizer.json"
CE_MAX_TOKENS = 512
URL_RE = re.compile(r"https?://\S+")
AUTHORITY_PRIORITY: Dict[str, int] = {"canonical": 0, "derived": 1, "ephemeral": 2, "archived": 3}
STATUS_FIELD_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?status\s*:\s*([A-Za-z0-9_-]+)")
ATOMIC_CTX_RE = re.compile(r"^\[file:\s*[^\]|]+(?:\s*\|\s*section:\s*[^\]]*)?\]\s*")
LEGACY_CTX_RE = re.compile(r"^\[[^\]]+\]\n")
DATE_PREFIX_RE = re.compile(
    r"^\s*(?:\[?\d{4}[-/]\d{2}[-/]\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\]?\s*[-:|]*\s*"
    r"|\d{2}:\d{2}(?::\d{2})?\s*[-:|]*\s*)"
)


@dataclass(frozen=True)
class ModelProfile:
    """Single source of truth for embedding model configuration."""

    profile_id: str
    model_name: str
    backend: str = "onnx"
    onnx_files: Tuple[str, ...] = (
        "model.onnx",
        "model_quantized.onnx",
        "onnx/model.onnx",
        "onnx/model_quantized.onnx",
    )
    tokenizer_file: str = "tokenizer.json"
    dim: int = 384
    query_prefix: str = ""
    passage_prefix: str = ""
    max_tokens: int = 512
    truncation: str = "right"
    normalize_embeddings: bool = True
    pooling: str = "mean"
    floor_dense: float = 0.50
    floor_bm25: float = 0.50
    reserve_bg_margin: float = 0.03
    reserve_bg_min_chunks: int = 10
    reserve_bg_scope: str = DEFAULT_RESERVE_BG_SCOPE
    reserve_bg_lang_shortage: str = DEFAULT_RESERVE_BG_SHORTAGE
    reserve_cross_lang_floor_dense: Optional[float] = DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE
    reserve_gate: str = DEFAULT_RESERVE_GATE
    reserve_ce_threshold_logit: float = DEFAULT_RESERVE_CE_THRESHOLD_LOGIT
    reserve_ce_max_candidates_per_layer: int = DEFAULT_RESERVE_CE_MAX_CANDIDATES_PER_LAYER
    reserve_ce_max_candidates_total: int = DEFAULT_RESERVE_CE_MAX_CANDIDATES_TOTAL
    reserve_ce_model_path: Optional[str] = None
    reserve_min_net_body_chars: int = DEFAULT_RESERVE_MIN_NET_BODY_CHARS

    @property
    def reserve_high_floor_dense(self) -> Optional[float]:
        """Backward-compatible alias for unified reserve_cross_lang_floor_dense (D18)."""
        return self.reserve_cross_lang_floor_dense

    def to_meta_dict(self, resolved_onnx_path: Optional[str] = None) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "model_name": self.model_name,
            "resolved_onnx_path": resolved_onnx_path,
            "dim": self.dim,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
        }


BUILTIN_PROFILES: Dict[str, ModelProfile] = {
    "multilingual-e5-small-onnx": ModelProfile(
        profile_id="multilingual-e5-small-onnx",
        model_name="intfloat/multilingual-e5-small",
        backend="onnx",
        onnx_files=(
            "model.onnx",
            "model_quantized.onnx",
            "onnx/model.onnx",
            "onnx/model_quantized.onnx",
        ),
        tokenizer_file="tokenizer.json",
        dim=384,
        query_prefix="query: ",
        passage_prefix="passage: ",
        max_tokens=512,
        truncation="right",
        normalize_embeddings=True,
        pooling="mean",
        floor_dense=0.72,
        floor_bm25=0.50,
        reserve_bg_margin=0.03,
        reserve_bg_min_chunks=10,
        reserve_bg_scope=DEFAULT_RESERVE_BG_SCOPE,
        reserve_bg_lang_shortage=DEFAULT_RESERVE_BG_SHORTAGE,
        reserve_cross_lang_floor_dense=DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE,
    ),
    "generic-minilm-onnx": ModelProfile(
        profile_id="generic-minilm-onnx",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        backend="onnx",
        onnx_files=(
            "model.onnx",
            "model_quantized.onnx",
            "onnx/model.onnx",
            "onnx/model_quantized.onnx",
        ),
        tokenizer_file="tokenizer.json",
        dim=384,
        query_prefix="",
        passage_prefix="",
        max_tokens=256,
        truncation="right",
        normalize_embeddings=True,
        pooling="mean",
        floor_dense=0.35,
        floor_bm25=0.50,
        # Uncalibrated for MiniLM; 0.03 is a provisional initial value.
        reserve_bg_margin=0.03,
        reserve_bg_min_chunks=10,
        reserve_bg_scope=DEFAULT_RESERVE_BG_SCOPE,
        reserve_bg_lang_shortage=DEFAULT_RESERVE_BG_SHORTAGE,
        reserve_cross_lang_floor_dense=None,
    ),
}


def _normalize_reserve_bg_settings(
    scope: Optional[str],
    shortage: Optional[str],
    cross_floor: Optional[float],
    source_label: str = "config",
) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    """Validate reserve_bg_* settings and clamp reserve_cross_lang_floor_dense >= 0.76 with warning."""
    out_scope: Optional[str] = None
    if scope is not None:
        s_val = str(scope).strip()
        if s_val not in VALID_RESERVE_BG_SCOPES:
            raise ValueError(
                f"Invalid reserve_bg_scope '{s_val}' in {source_label}: "
                f"expected one of {VALID_RESERVE_BG_SCOPES}."
            )
        out_scope = s_val

    out_shortage: Optional[str] = None
    if shortage is not None:
        sh_val = str(shortage).strip()
        if sh_val not in VALID_RESERVE_BG_SHORTAGES:
            raise ValueError(
                f"Invalid reserve_bg_lang_shortage '{sh_val}' in {source_label}: "
                f"expected one of {VALID_RESERVE_BG_SHORTAGES}."
            )
        out_shortage = sh_val

    out_cross_floor: Optional[float] = None
    if cross_floor is not None:
        cf_val = float(cross_floor)
        if cf_val < MIN_CROSS_LANG_FLOOR_DENSE:
            print(
                f"WARNING: reserve_cross_lang_floor_dense={cf_val} in {source_label} "
                f"is below {MIN_CROSS_LANG_FLOOR_DENSE:.2f}; clamping to {MIN_CROSS_LANG_FLOOR_DENSE:.2f}.",
                file=sys.stderr,
            )
            cf_val = MIN_CROSS_LANG_FLOOR_DENSE
        out_cross_floor = cf_val

    return out_scope, out_shortage, out_cross_floor


def _validate_reserve_gate(gate: Optional[str], source_label: str = "config") -> Optional[str]:
    """Validate reserve_gate value ('dense' | 'cross_encoder')."""
    if gate is None:
        return None
    val = str(gate).strip()
    if val not in VALID_RESERVE_GATES:
        raise ValueError(
            f"Invalid reserve_gate '{val}' in {source_label}: "
            f"expected one of {VALID_RESERVE_GATES}."
        )
    return val


def load_model_profile(profile_spec: Optional[str]) -> ModelProfile:
    """Resolve a built-in ModelProfile ID or load from a JSON/YAML file path."""
    spec = (profile_spec or DEFAULT_PROFILE_ID).strip()
    if spec in BUILTIN_PROFILES:
        return BUILTIN_PROFILES[spec]
    p = Path(spec).expanduser()
    if not p.is_file():
        avail = ", ".join(sorted(BUILTIN_PROFILES))
        raise ValueError(f"Unknown ModelProfile '{spec}'. Built-in presets: {avail}; or provide a valid JSON file path.")
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
            data = yaml.safe_load(raw_text)
        except ImportError as e:
            raise ValueError(f"YAML profile requires PyYAML, or use JSON format: {e}") from e
    else:
        data = json.loads(raw_text)
    if not isinstance(data, dict) or "profile_id" not in data or "model_name" not in data:
        raise ValueError(f"Invalid ModelProfile file '{p}': must contain 'profile_id' and 'model_name'.")
    onnx_files = tuple(data.get("onnx_files", ModelProfile.onnx_files))
    raw_cross_floor = (
        data["reserve_cross_lang_floor_dense"]
        if "reserve_cross_lang_floor_dense" in data
        else data.get("reserve_high_floor_dense")
    )
    eff_scope, eff_shortage, eff_cross_floor = _normalize_reserve_bg_settings(
        data.get("reserve_bg_scope"),
        data.get("reserve_bg_lang_shortage"),
        raw_cross_floor,
        source_label=f"profile '{p}'",
    )
    has_floor_key = ("reserve_cross_lang_floor_dense" in data) or ("reserve_high_floor_dense" in data)
    raw_gate = data.get("reserve_gate", DEFAULT_RESERVE_GATE)
    eff_gate = _validate_reserve_gate(raw_gate, source_label=f"profile '{p}'")
    return ModelProfile(
        profile_id=str(data["profile_id"]),
        model_name=str(data["model_name"]),
        backend=str(data.get("backend", "onnx")),
        onnx_files=onnx_files,
        tokenizer_file=str(data.get("tokenizer_file", "tokenizer.json")),
        dim=int(data.get("dim", 384)),
        query_prefix=str(data.get("query_prefix", "")),
        passage_prefix=str(data.get("passage_prefix", "")),
        max_tokens=int(data.get("max_tokens", 512)),
        truncation=str(data.get("truncation", "right")),
        normalize_embeddings=bool(data.get("normalize_embeddings", True)),
        pooling=str(data.get("pooling", "mean")),
        floor_dense=float(data.get("floor_dense", 0.50)),
        floor_bm25=float(data.get("floor_bm25", 0.50)),
        reserve_bg_margin=float(data.get("reserve_bg_margin", 0.03)),
        reserve_bg_min_chunks=int(data.get("reserve_bg_min_chunks", 10)),
        reserve_bg_scope=eff_scope or DEFAULT_RESERVE_BG_SCOPE,
        reserve_bg_lang_shortage=eff_shortage or DEFAULT_RESERVE_BG_SHORTAGE,
        reserve_cross_lang_floor_dense=(
            eff_cross_floor if has_floor_key else DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE
        ),
        reserve_gate=eff_gate or DEFAULT_RESERVE_GATE,
        reserve_ce_threshold_logit=float(
            data.get("reserve_ce_threshold_logit", DEFAULT_RESERVE_CE_THRESHOLD_LOGIT)
        ),
        reserve_ce_max_candidates_per_layer=int(
            data.get("reserve_ce_max_candidates_per_layer", DEFAULT_RESERVE_CE_MAX_CANDIDATES_PER_LAYER)
        ),
        reserve_ce_max_candidates_total=int(
            data.get("reserve_ce_max_candidates_total", DEFAULT_RESERVE_CE_MAX_CANDIDATES_TOTAL)
        ),
        reserve_ce_model_path=(
            str(data["reserve_ce_model_path"]) if data.get("reserve_ce_model_path") else None
        ),
        reserve_min_net_body_chars=int(
            data.get("reserve_min_net_body_chars", DEFAULT_RESERVE_MIN_NET_BODY_CHARS)
        ),
    )


def now_str() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def load_archived_slugs(inventory_path: Optional[Path]) -> set[str]:
    """Return set of goal slugs whose decision column contains クローズ or closed."""
    slugs: set[str] = set()
    if not inventory_path or not inventory_path.is_file():
        return slugs
    slug_idx, dec_idx = 0, 4
    for line in inventory_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 2 or all(set(c) <= {"-"} for c in cols):
            continue
        if cols[0] == "slug":
            for idx, name in enumerate(cols):
                if name == "slug":
                    slug_idx = idx
                elif name in ("ユーザー決定", "decision", "status"):
                    dec_idx = idx
            continue
        if len(cols) > max(slug_idx, dec_idx):
            val = cols[dec_idx].lower()
            if "クローズ" in cols[dec_idx] or "closed" in val:
                slugs.add(cols[slug_idx])
    return slugs


def resolve_rel(p: str, root: Path) -> str:
    """Resolve a path (~/-prefixed, relative to root, or absolute) to root-relative str."""
    s = str(p)
    if s.startswith("~/"):
        return s[2:]
    path = Path(s)
    if path.is_absolute():
        return str(path.resolve().relative_to(root.resolve()))
    return s.lstrip("/")


def _load_structured_file(cfg_path: Path) -> Any:
    raw = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
            return yaml.safe_load(raw)
        except ImportError as e:
            raise RuntimeError(f"YAML config requires PyYAML, or use JSON format: {e}") from e
    return json.loads(raw)


def load_corpus_config(corpus_cfg: Path, root: Path) -> Tuple[List[Tuple[Path, Dict[str, Any]]], List[Dict[str, Any]], bool]:
    """Load corpus config (list or {sources, authority_resolvers}) and return (items, resolvers, has_explicit_resolvers)."""
    raw_cfg = _load_structured_file(corpus_cfg)
    if isinstance(raw_cfg, dict):
        sources = raw_cfg.get("sources", [])
        resolvers = list(raw_cfg.get("authority_resolvers", []))
        has_explicit = "authority_resolvers" in raw_cfg
    elif isinstance(raw_cfg, list):
        sources = raw_cfg
        resolvers = []
        has_explicit = False
    else:
        raise ValueError(f"Invalid corpus config format in {corpus_cfg}")

    seen, out = set(), []
    root_resolved = root.resolve()
    for src in sources:
        excludes = src.get("exclude", [])
        for pat in src["paths"]:
            rel_pat = pat[2:] if pat.startswith("~/") else pat
            for p in sorted(root_resolved.glob(rel_pat)):
                if not p.is_file():
                    continue
                rel = str(p.relative_to(root_resolved))
                if any(fnmatch.fnmatch(p.name, ex) or fnmatch.fnmatch(rel, ex) for ex in excludes):
                    continue
                if rel not in seen:
                    seen.add(rel)
                    out.append((p, src))
    return out, resolvers, has_explicit


def load_corpus_settings(corpus_cfg: Path) -> Dict[str, Any]:
    """Load optional top-level corpus settings (dedup, authority_weights, reserve_k, reserve_bg_*)."""
    raw_cfg = _load_structured_file(corpus_cfg)
    if not isinstance(raw_cfg, dict):
        return {}
    raw_cross_floor = (
        raw_cfg["reserve_cross_lang_floor_dense"]
        if "reserve_cross_lang_floor_dense" in raw_cfg
        else raw_cfg.get("reserve_high_floor_dense")
    )
    eff_scope, eff_shortage, eff_cross_floor = _normalize_reserve_bg_settings(
        raw_cfg.get("reserve_bg_scope"),
        raw_cfg.get("reserve_bg_lang_shortage"),
        raw_cross_floor,
        source_label=f"corpus '{corpus_cfg}'",
    )
    eff_gate = _validate_reserve_gate(raw_cfg.get("reserve_gate"), source_label=f"corpus '{corpus_cfg}'")
    return {
        "dedup": raw_cfg.get("dedup"),
        "dedup_tiebreak": raw_cfg.get("dedup_tiebreak"),
        "authority_weights": raw_cfg.get("authority_weights"),
        "reserve_k": raw_cfg.get("reserve_k"),
        "reserve_bg_scope": eff_scope,
        "reserve_bg_lang_shortage": eff_shortage,
        "reserve_cross_lang_floor_dense": eff_cross_floor,
        "reserve_gate": eff_gate,
        "reserve_ce_threshold_logit": raw_cfg.get("reserve_ce_threshold_logit"),
        "reserve_ce_max_candidates_per_layer": raw_cfg.get("reserve_ce_max_candidates_per_layer"),
        "reserve_ce_max_candidates_total": raw_cfg.get("reserve_ce_max_candidates_total"),
        "reserve_ce_model_path": raw_cfg.get("reserve_ce_model_path"),
        "reserve_min_net_body_chars": raw_cfg.get("reserve_min_net_body_chars"),
    }


def load_corpus(corpus_cfg: Path, root: Path) -> List[Tuple[Path, Dict[str, Any]]]:
    """Load corpus.json and return list of (Path, source_dict) in deterministic order."""
    items, _, _ = load_corpus_config(corpus_cfg, root)
    return items


def _ctx_prefix(rel: str, headings: List[str]) -> str:
    path_str = " > ".join(h for h in headings if h)
    return f"[{rel} | {path_str}]\n" if path_str else f"[{rel}]\n"


def _split_window(lines_with_no: List[Tuple[int, str]], rel: str, headings: List[str], size: int) -> List[Tuple[int, str]]:
    prefix = _ctx_prefix(rel, headings)
    out, buf, start = [], [], lines_with_no[0][0]
    for ln, line in lines_with_no:
        if not buf:
            start = ln
        buf.append(line)
        if sum(len(x) + 1 for x in buf) >= size:
            out.append((start, prefix + "\n".join(buf)))
            buf = []
    if buf:
        out.append((start, prefix + "\n".join(buf)))
    return out


def _has_body_content(lines_with_no: List[Tuple[int, str]]) -> bool:
    """Return True if lines contain at least one non-empty, non-heading line."""
    return any(line.strip() and not HEADING_ANY_RE.match(line) for _, line in lines_with_no)


def chunk_heading(path: Path, rel: str, size: int = 800) -> List[Tuple[int, str]]:
    headings = ["", "", ""]
    sections, cur = [], []
    cur_h = list(headings)
    for ln, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        m = HEADING_ANY_RE.match(line)
        if m:
            if _has_body_content(cur):
                sections.append((cur_h, cur))
                cur = []
            lvl = len(m.group(1))
            if lvl <= 3:
                headings[lvl - 1] = m.group(2)
                for j in range(lvl, 3):
                    headings[j] = ""
            cur_h = list(headings)
            cur.append((ln, line))
        else:
            cur.append((ln, line))
    if _has_body_content(cur):
        sections.append((cur_h, cur))
    chunks = []
    for h, lns in sections:
        for s_ln, txt in _split_window(lns, rel, h, size):
            chunks.append((s_ln, txt))
    return chunks


def chunk_record(path: Path, rel: str, min_size: int = 150, max_size: int = 400) -> List[Tuple[int, str]]:
    headings = ["", "", ""]
    records: List[Tuple[List[str], List[Tuple[int, str]]]] = []
    cur_rec: List[Tuple[int, str]] = []
    cur_h = list(headings)

    def flush_rec(force_drop_heading_only: bool = False) -> None:
        nonlocal cur_rec
        if _has_body_content(cur_rec):
            records.append((list(cur_h), cur_rec))
            cur_rec = []
        elif force_drop_heading_only:
            cur_rec = []

    for ln, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        m = HEADING_ANY_RE.match(line)
        if m:
            if _has_body_content(cur_rec):
                flush_rec()
            lvl = len(m.group(1))
            if lvl <= 3:
                headings[lvl - 1] = m.group(2)
                for j in range(lvl, 3):
                    headings[j] = ""
            cur_h = list(headings)
            cur_rec.append((ln, line))
            continue
        s = line.strip()
        if s.startswith("|"):
            if all(set(c.strip()) <= {"-"} for c in s.strip("|").split("|")):
                continue
            flush_rec()
            cur_rec.append((ln, line))
            flush_rec()
        elif LIST_RE.match(line):
            flush_rec()
            cur_rec.append((ln, line))
        else:
            cur_rec.append((ln, line))
    flush_rec(force_drop_heading_only=True)

    merged: List[Tuple[List[str], List[Tuple[int, str]]]] = []
    for h, lns in records:
        txt_len = sum(len(x) + 1 for _, x in lns)
        if (merged and merged[-1][0] == h
                and sum(len(x) + 1 for _, x in merged[-1][1]) < min_size
                and sum(len(x) + 1 for _, x in merged[-1][1]) + txt_len <= max_size):
            merged[-1][1].extend(lns)
        else:
            merged.append((h, list(lns)))

    chunks = []
    for h, lns in merged:
        for s_ln, txt in _split_window(lns, rel, h, max_size):
            chunks.append((s_ln, txt))
    return chunks


ATOMIC_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
ATOMIC_BULLET_RE = re.compile(r"^(?:[-*]|\d+\.)\s+")


def _atomic_ctx_prefix(rel: str, headings: List[str]) -> str:
    fname = Path(rel).name
    sec = " > ".join(h for h in headings if h)
    return f"[file: {fname} | section: {sec}] " if sec else f"[file: {fname}] "


def chunk_atomic_item(path: Path, rel: str) -> List[Tuple[int, str]]:
    """Split an atomic-item Markdown file into 1-item = 1-chunk blocks with parent context."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start_idx = 0
    if lines and lines[0].strip() == "---":
        for idx in range(1, min(len(lines), 60)):
            if lines[idx].strip() == "---":
                start_idx = idx + 1
                break

    headings = ["", "", "", ""]
    items: List[Tuple[int, List[str], List[str]]] = []
    cur_lines: List[Tuple[int, str]] = []
    cur_headings: List[str] = list(headings)
    in_bullet = False
    in_subitem = False

    def flush_item() -> None:
        nonlocal cur_lines, in_bullet, in_subitem
        if _has_body_content(cur_lines):
            s_ln = cur_lines[0][0]
            body = "\n".join(txt for _, txt in cur_lines).strip()
            if body:
                items.append((s_ln, list(cur_headings), [body]))
        cur_lines = []
        in_bullet = False
        in_subitem = False

    for ln, line in enumerate(lines[start_idx:], start=start_idx + 1):
        hm = ATOMIC_HEADING_RE.match(line)
        if hm:
            flush_item()
            lvl = len(hm.group(1))
            if lvl <= 2:
                headings[lvl - 1] = hm.group(2)
                for j in range(lvl, 4):
                    headings[j] = ""
                cur_headings = list(headings)
            else:
                # Subheading (### / ####) is treated as an item block under parent H1 > H2
                cur_headings = list(headings[:2])
                headings[lvl - 1] = hm.group(2)
                for j in range(lvl, 4):
                    headings[j] = ""
                cur_lines = [(ln, line)]
                in_subitem = True
            continue

        if ATOMIC_BULLET_RE.match(line):
            flush_item()
            cur_headings = list(headings[:2]) if in_subitem else list(headings)
            cur_lines = [(ln, line)]
            in_bullet = True
            in_subitem = False
            continue

        if not line.strip():
            if cur_lines and not in_subitem:
                flush_item()
            elif cur_lines and in_subitem:
                # Keep blank line inside subheading item only if followed by content
                cur_lines.append((ln, line))
            continue

        if not cur_lines:
            cur_headings = list(headings)
            cur_lines = [(ln, line)]
        else:
            cur_lines.append((ln, line))

    flush_item()
    out: List[Tuple[int, str]] = []
    for s_ln, h_ctx, body_parts in items:
        prefix = _atomic_ctx_prefix(rel, h_ctx)
        out.append((s_ln, prefix + "\n".join(body_parts)))
    return out


def _glob_match(rel: str, pattern: str) -> bool:
    """Match a POSIX relative path against a glob pattern supporting '**'."""
    rel_norm = rel.replace("\\", "/").lstrip("/")
    pat_norm = pattern.replace("\\", "/").lstrip("/")
    if pat_norm.startswith("~/"):
        pat_norm = pat_norm[2:]
    if "**" not in pat_norm:
        return fnmatch.fnmatch(rel_norm, pat_norm)
    parts = [re.escape(p) for p in pat_norm.split("**")]
    regex = "^" + ".*".join(parts) + "$"
    return re.match(regex, rel_norm) is not None


def _parse_frontmatter(path: Path) -> Dict[str, str]:
    """Parse simple key: value pairs from leading YAML frontmatter using stdlib only."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    if not lines or lines[0].strip() != "---":
        return {}
    meta: Dict[str, str] = {}
    for line in lines[1:50]:
        s = line.strip()
        if s == "---":
            break
        if ":" in s and not s.startswith("#"):
            k, v = s.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip("\"'")
    return meta


def _load_ledger_slugs(ledger_path: Optional[Path], close_keyword: str = "クローズ") -> set[str]:
    """Return set of goal slugs whose decision/status column contains close_keyword or closed."""
    slugs: set[str] = set()
    if not ledger_path or not ledger_path.is_file():
        return slugs
    slug_idx, dec_idx = 0, 4
    kw_low = close_keyword.lower()
    for line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 2 or all(set(c) <= {"-"} for c in cols):
            continue
        if cols[0] == "slug":
            for idx, name in enumerate(cols):
                if name == "slug":
                    slug_idx = idx
                elif name in ("ユーザー決定", "decision", "status"):
                    dec_idx = idx
            continue
        if len(cols) > max(slug_idx, dec_idx):
            val = cols[dec_idx].lower()
            if close_keyword in cols[dec_idx] or kw_low in val or "closed" in val:
                slugs.add(cols[slug_idx])
    return slugs


class AuthorityResolverPipeline:
    """Priority-ordered file-level and chunk-level authority resolver adapters."""

    def __init__(
        self,
        root: Path,
        global_resolvers: List[Dict[str, Any]],
        has_explicit_resolvers: bool,
        legacy_inventory_path: Optional[Path] = None,
    ):
        self.root = root
        self.global_resolvers = sorted(
            global_resolvers, key=lambda r: int(r.get("priority", 100))
        )
        self.has_explicit_resolvers = has_explicit_resolvers
        self.legacy_archived_slugs = (
            set() if has_explicit_resolvers else load_archived_slugs(legacy_inventory_path)
        )
        self._ledger_cache: Dict[Tuple[str, str], set[str]] = {}

    def _get_ledger_slugs(self, ledger_rel: str, close_kw: str) -> set[str]:
        key = (ledger_rel, close_kw)
        if key not in self._ledger_cache:
            lp = Path(ledger_rel).expanduser()
            if not lp.is_absolute():
                lp = self.root / lp
            self._ledger_cache[key] = _load_ledger_slugs(lp, close_kw)
        return self._ledger_cache[key]

    def _eval_file_rule(self, rule: Dict[str, Any], path: Path, rel: str, src: Dict[str, Any]) -> Optional[str]:
        rtype = rule.get("type")
        if rtype == "corpus_explicit":
            pats = rule.get("paths") or ([rule["path"]] if "path" in rule else [])
            if any(_glob_match(rel, p) for p in pats):
                return rule.get("authority")
        elif rtype == "path_date_folder":
            regex = rule.get("regex", r"(^|/)backup-\d{8}/")
            if re.search(regex, rel.replace("\\", "/")):
                return rule.get("authority", "archived")
        elif rtype == "frontmatter":
            fm = _parse_frontmatter(path)
            key = str(rule.get("key", "status")).lower()
            if key in fm:
                val = fm[key].lower()
                if "map" in rule and isinstance(rule["map"], dict):
                    mapped = {str(k).lower(): str(v) for k, v in rule["map"].items()}
                    if val in mapped:
                        return mapped[val]
                elif val == str(rule.get("value", "")).lower():
                    return rule.get("authority", "archived")
        elif rtype == "ledger_table":
            target_kind = rule.get("kind", "goal")
            if src.get("kind") == target_kind:
                lpath = rule.get("ledger_path", "goal_inventory.md")
                kw = rule.get("close_keyword", "クローズ")
                if path.parent.name in self._get_ledger_slugs(lpath, kw):
                    return rule.get("authority", "archived")
        return None

    def resolve_file_authority(self, path: Path, rel: str, src: Dict[str, Any]) -> str:
        src_rules = sorted(src.get("authority_resolvers", []), key=lambda r: int(r.get("priority", 100)))
        for rule in src_rules + self.global_resolvers:
            if rule.get("type") == "item_status":
                continue
            auth = self._eval_file_rule(rule, path, rel, src)
            if auth:
                return auth
        if not self.has_explicit_resolvers and src.get("kind") == "goal" and path.parent.name in self.legacy_archived_slugs:
            return "archived"
        return src.get("authority", "canonical")

    def resolve_chunk_authority(self, chunk_text: str, file_authority: str, src: Dict[str, Any]) -> Tuple[str, Optional[str]]:
        """Apply chunk-level resolvers (item_status); chunk granularity overrides file granularity."""
        src_rules = sorted(src.get("authority_resolvers", []), key=lambda r: int(r.get("priority", 100)))
        for rule in src_rules + self.global_resolvers:
            if rule.get("type") != "item_status":
                continue
            field_name = str(rule.get("field", "status"))
            pat = re.compile(rf"(?im)^\s*(?:[-*]\s*)?{re.escape(field_name)}\s*:\s*([A-Za-z0-9_-]+)")
            m = pat.search(chunk_text)
            if m:
                val = m.group(1).lower()
                mapping = {str(k).lower(): str(v) for k, v in rule.get("map", {}).items()}
                if val in mapping:
                    return mapping[val], val
        return file_authority, None


def _file_authority(path: Path, src: Dict[str, Any], archived_slugs: set[str]) -> str:
    if src["kind"] == "goal" and path.parent.name in archived_slugs:
        return "archived"
    return src["authority"]


def chunk_file(
    path: Path,
    src: Dict[str, Any],
    root: Path,
    archived_slugs: set[str],
    resolver: Optional[AuthorityResolverPipeline] = None,
) -> List[Dict[str, Any]]:
    rel = str(path.resolve().relative_to(root.resolve()))
    kind = src["kind"]
    file_auth = (
        resolver.resolve_file_authority(path, rel, src)
        if resolver is not None
        else _file_authority(path, src, archived_slugs)
    )
    chunker_type = src.get("chunker", "heading")
    if chunker_type == "atomic_item":
        raw = chunk_atomic_item(path, rel)
    elif chunker_type == "record":
        raw = chunk_record(path, rel)
    else:
        raw = chunk_heading(path, rel)
    legacy_type = KIND_TO_TYPE.get(kind, kind)
    out = []
    for s, t in raw:
        chunk_auth = file_auth
        item_status = None
        if resolver is not None:
            chunk_auth, item_status = resolver.resolve_chunk_authority(t, file_auth, src)
        if item_status is None and chunker_type == "atomic_item":
            m_st = STATUS_FIELD_RE.search(t)
            if m_st:
                item_status = m_st.group(1).lower()
        entry: Dict[str, Any] = {
            "file": rel, "line": s, "text": t,
            "source": src["id"], "kind": kind, "authority": chunk_auth, "type": legacy_type,
            "lang_bucket": classify_lang_bucket(t),
        }
        if item_status is not None:
            entry["item_status"] = item_status
        out.append(entry)
    return out


def _strip_context_prefix(text: str) -> str:
    """Strip indexing context prefix so identical bodies hash identically across files."""
    if text.startswith("[file: "):
        return ATOMIC_CTX_RE.sub("", text, count=1)
    return LEGACY_CTX_RE.sub("", text, count=1)


def _extract_net_body(text: str) -> str:
    """Return chunk body with context prefix and Markdown heading lines (#..######) removed."""
    stripped = _strip_context_prefix(text)
    body_lines = [ln for ln in stripped.splitlines() if not HEADING_ANY_RE.match(ln)]
    return "\n".join(body_lines)


def _net_body_nonws_chars(text: str) -> int:
    """Count non-whitespace characters in the net body (excluding context prefix and headings)."""
    return sum(1 for ch in _extract_net_body(text) if not ch.isspace())


def _is_heading_only_chunk(text: str) -> bool:
    """Return True if chunk has zero non-whitespace net body characters."""
    return _net_body_nonws_chars(text) == 0


def _is_cjk_char(ch: str) -> bool:
    return (
        ("\u3040" <= ch <= "\u30ff")
        or ("\u31f0" <= ch <= "\u31ff")
        or ("\uff65" <= ch <= "\uff9f")
        or ("\u4e00" <= ch <= "\u9fff")
        or ("\u3400" <= ch <= "\u4dbf")
        or ("\uf900" <= ch <= "\ufaff")
        or ("\uac00" <= ch <= "\ud7af")
        or ("\u1100" <= ch <= "\u11ff")
        or ("\u3130" <= ch <= "\u318f")
    )


def _is_latin_char(ch: str) -> bool:
    return (
        ("A" <= ch <= "Z")
        or ("a" <= ch <= "z")
        or ("\u00c0" <= ch <= "\u024f" and ch.isalpha())
    )


def classify_lang_bucket(text: str) -> str:
    """Deterministic character-class bucket ('cjk' | 'latin' | 'other') for chunk body."""
    body = _strip_context_prefix(text)
    body = URL_RE.sub("", body)
    total = 0
    cjk = 0
    latin = 0
    for ch in body:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("P", "S", "Z", "C"):
            continue
        total += 1
        if _is_cjk_char(ch):
            cjk += 1
        elif _is_latin_char(ch):
            latin += 1
    if total == 0:
        return "other"
    r_cjk = cjk / total
    r_latin = latin / total
    if r_cjk >= 0.20:
        return "cjk"
    if r_latin >= 0.50:
        return "latin"
    return "other"


def compute_dedup_hash(text: str, dedup_mode: str = DEFAULT_DEDUP_MODE) -> str:
    """Compute exact or lightweight-normalized SHA-256 hash of a chunk body."""
    body = _strip_context_prefix(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if dedup_mode == "exact":
        return hashlib.sha256(body.encode("utf-8")).hexdigest()
    norm_lines: List[str] = []
    for ln in body.splitlines():
        s = re.sub(r"^(?:\s*>\s*)+", "", ln)
        if re.match(r"^\s*#{1,6}\s+", s):
            continue
        s = DATE_PREFIX_RE.sub("", s)
        s = s.strip()
        if s:
            norm_lines.append(s)
    if not norm_lines:
        for ln in body.splitlines():
            s = re.sub(r"^(?:\s*>\s*)+", "", ln)
            s = re.sub(r"^\s*#{1,6}\s+", "", s)
            s = DATE_PREFIX_RE.sub("", s).strip()
            if s:
                norm_lines.append(s)
    norm_text = re.sub(r"\s+", " ", " ".join(norm_lines)).strip()
    if not norm_text:
        return hashlib.sha256(body.encode("utf-8")).hexdigest()
    return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()


def _dedup_sort_key(idx_and_chunk: Tuple[int, Dict[str, Any]], tiebreak: str) -> Tuple[Any, ...]:
    _, c = idx_and_chunk
    auth = c.get("authority", "canonical")
    prio = AUTHORITY_PRIORITY.get(auth, 99)
    f = str(c.get("file", ""))
    ln = int(c.get("line", 0))
    if tiebreak == "latest" or (tiebreak == "auto" and auth == "ephemeral"):
        # Negate ordinal/char codes for descending file path, then descending line
        inv_f = tuple(-ord(ch) for ch in f) + (1,)
        return (prio, inv_f, -ln)
    return (prio, f, ln)


def deduplicate_chunks(
    chunks: List[Dict[str, Any]],
    dedup_mode: str = DEFAULT_DEDUP_MODE,
    tiebreak: str = "auto",
    max_sources: int = 10,
) -> Tuple[List[Dict[str, Any]], List[int], int]:
    """Collapse duplicate chunks at index time, preserving highest-priority authority as representative.

    Note: `duplicate_count` is recorded for observability only and MUST NOT be used as a positive score boost.
    """
    if dedup_mode == "off" or not chunks:
        return list(chunks), list(range(len(chunks))), 0

    groups: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    order: List[str] = []
    for idx, c in enumerate(chunks):
        h = compute_dedup_hash(c["text"], dedup_mode=dedup_mode)
        if h not in groups:
            groups[h] = []
            order.append(h)
        groups[h].append((idx, c))

    deduped: List[Dict[str, Any]] = []
    kept_indices: List[int] = []
    collapsed = 0
    for h in order:
        grp = groups[h]
        grp_sorted = sorted(grp, key=lambda item: _dedup_sort_key(item, tiebreak))
        rep_idx, rep = grp_sorted[0]
        rep_copy = dict(rep)
        dup_cnt = len(grp_sorted) - 1
        if dup_cnt > 0:
            collapsed += dup_cnt
            rep_copy["duplicate_count"] = dup_cnt
            rep_copy["duplicate_sources"] = [
                f"{c['file']}:{c['line']}" for _, c in grp_sorted[1 : 1 + max_sources]
            ]
        else:
            rep_copy.pop("duplicate_count", None)
            rep_copy.pop("duplicate_sources", None)
        deduped.append(rep_copy)
        kept_indices.append(rep_idx)

    return deduped, kept_indices, collapsed


class ModelLoadError(RuntimeError):
    """Raised when embedding model initialization or verification fails in hybrid mode."""


def _list_dir_files(d: Path, limit: int = 30) -> List[str]:
    if not d.is_dir():
        return []
    files = []
    for p in sorted(d.rglob("*")):
        if p.is_file():
            files.append(str(p.relative_to(d)))
            if len(files) >= limit:
                files.append("... (truncated)")
                break
    return files


def _format_fail_fast(
    profile: ModelProfile,
    model_dir: Path,
    reason: str,
    searched_paths: List[Path],
) -> str:
    existing = _list_dir_files(model_dir)
    searched_str = "\n".join(f"  - {p}" for p in searched_paths) if searched_paths else "  (none)"
    existing_str = "\n".join(f"  - {f}" for f in existing) if existing else (
        "  (directory does not exist)" if not model_dir.exists() else "  (no files found)"
    )
    return (
        f"ERROR: Model load failed for profile '{profile.profile_id}' (mode=hybrid): {reason}\n"
        f"Searched paths:\n{searched_str}\n"
        f"Existing files in '{model_dir}':\n{existing_str}\n"
        f"Resolution: verify --model-dir / MEMORY_SEARCH_MODEL_DIR and --profile '{profile.profile_id}', "
        f"or explicitly pass --mode bm25 to run in BM25-only mode."
    )


class Embedder:
    """Local ONNX embedder driven by ModelProfile. Fails fast on missing/mismatched artifacts."""

    def __init__(self, model_dir: Path, profile: ModelProfile):
        self.profile = profile
        searched: List[Path] = []
        if not model_dir.is_dir():
            raise ModelLoadError(_format_fail_fast(profile, model_dir, f"model directory not found: {model_dir}", searched))

        tok_path = model_dir / profile.tokenizer_file
        searched.append(tok_path)
        onnx_path: Optional[Path] = None
        for cand in profile.onnx_files:
            p = model_dir / cand
            searched.append(p)
            if p.is_file():
                onnx_path = p
                break

        if not tok_path.is_file():
            raise ModelLoadError(_format_fail_fast(profile, model_dir, f"tokenizer file '{profile.tokenizer_file}' not found", searched))
        if onnx_path is None:
            raise ModelLoadError(_format_fail_fast(profile, model_dir, f"none of onnx_files {list(profile.onnx_files)} found", searched))

        self.resolved_onnx_path = str(onnx_path)
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as e:
            raise ModelLoadError(_format_fail_fast(profile, model_dir, f"missing embedding dependency: {e}", searched)) from e

        try:
            self.np = np
            self.tok = Tokenizer.from_file(str(tok_path))
            self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
            self.tok.enable_truncation(max_length=profile.max_tokens)
            self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.inputs = [i.name for i in self.sess.get_inputs()]
            dummy = self.embed([profile.query_prefix + "dimension check"])
        except Exception as e:
            raise ModelLoadError(_format_fail_fast(profile, model_dir, f"load/inference error: {e}", searched)) from e

        actual_dim = int(dummy.shape[1]) if dummy.ndim == 2 else -1
        if actual_dim != profile.dim:
            raise ModelLoadError(
                _format_fail_fast(
                    profile,
                    model_dir,
                    f"embedding dimension mismatch: expected {profile.dim}, got {actual_dim}",
                    searched,
                )
            )

    def embed(self, texts: List[str]):
        np = self.np
        if not texts:
            return np.zeros((0, self.profile.dim), dtype=np.float32)
        vecs = []
        for i in range(0, len(texts), 32):
            enc = self.tok.encode_batch(texts[i:i + 32])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            out = self.sess.run(None, feed)[0]
            if self.profile.pooling == "cls":
                v = out[:, 0, :]
            else:
                m = mask[..., None].astype(np.float32)
                denom = np.maximum(m.sum(1), 1e-9)
                v = (out * m).sum(1) / denom
            if self.profile.normalize_embeddings:
                norms = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                v = v / norms
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)


class StubEmbedder:
    """Deterministic lightweight embedder (dim=8) for offline doctor/codepath verification."""

    def __init__(self, profile: ModelProfile):
        import numpy as np
        self.np = np
        self.profile = profile
        self.resolved_onnx_path = "<stub>"

    def embed(self, texts: List[str]):
        np = self.np
        dim = self.profile.dim
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        rows = []
        for t in texts:
            vec = np.zeros(dim, dtype=np.float32)
            for tok in tokens(t):
                h = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:4], "little")
                vec[h % dim] += 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            else:
                vec[0] = 1.0
            rows.append(vec)
        return np.vstack(rows).astype(np.float32)


def init_embedder(
    model_dir: Path,
    profile: ModelProfile,
    mode: str,
    stub_embed: bool = False,
) -> Optional[Any]:
    if mode == "bm25":
        return None
    if stub_embed:
        return StubEmbedder(profile)
    return Embedder(model_dir, profile)


def load_index(
    idx_dir: Path,
    load_emb: bool = True,
    fail_on_missing_emb: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Any]:
    meta = json.loads((idx_dir / "meta.json").read_text(encoding="utf-8"))
    chunks = json.loads((idx_dir / "chunks.json").read_text(encoding="utf-8"))
    for c in chunks:
        if "lang_bucket" not in c:
            c["lang_bucket"] = classify_lang_bucket(c.get("text", ""))
    emb = None
    emb_path = idx_dir / "embeddings.npy"
    if load_emb and meta.get("mode", "hybrid") == "hybrid":
        if not emb_path.is_file():
            if fail_on_missing_emb:
                raise ModelLoadError(
                    f"ERROR: hybrid index '{idx_dir}' is missing embeddings.npy. "
                    f"Run `update` to rebuild or pass `--mode bm25`."
                )
            return meta, chunks, None
        try:
            import numpy as np
            emb = np.load(emb_path)
        except Exception as e:
            if fail_on_missing_emb:
                raise ModelLoadError(
                    f"ERROR: Failed to load embeddings.npy in '{idx_dir}': {e}. "
                    f"Run `update` to rebuild or pass `--mode bm25`."
                ) from e
    return meta, chunks, emb


def _build_authority_counts(chunks: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {"canonical": 0, "ephemeral": 0, "derived": 0, "archived": 0}
    for c in chunks:
        auth = c.get("authority", "canonical")
        counts[auth] = counts.get(auth, 0) + 1
    return counts


def _build_layer_counts(raw_counts: Dict[str, int], indexed_counts: Dict[str, int]) -> Dict[str, Any]:
    """Build layer_counts with accounting invariant: raw - collapsed.by_source_layer == indexed."""
    keys = ["canonical", "ephemeral", "derived", "archived"]
    for k in sorted(set(raw_counts) | set(indexed_counts)):
        if k not in keys:
            keys.append(k)
    raw_out = {k: int(raw_counts.get(k, 0)) for k in keys}
    indexed_out = {k: int(indexed_counts.get(k, 0)) for k in keys}
    collapsed_by_layer = {k: raw_out[k] - indexed_out[k] for k in keys}
    return {
        "raw": raw_out,
        "indexed": indexed_out,
        "collapsed": {
            "total": sum(collapsed_by_layer.values()),
            "by_source_layer": collapsed_by_layer,
        },
    }


def save_index(
    idx_dir: Path,
    new_chunks: List[Dict[str, Any]],
    new_emb: Any,
    hashes: Dict[str, str],
    file_count: int,
    built_stamp: Optional[str],
    mode: str,
    profile: ModelProfile,
    resolved_onnx_path: Optional[str] = None,
    empty_files_skipped: int = 0,
    total_chunks_raw: Optional[int] = None,
    dedup_collapsed_chunks: int = 0,
    dedup_mode: str = DEFAULT_DEDUP_MODE,
    authority_weights: Optional[Dict[str, float]] = None,
    reserve_k: int = DEFAULT_RESERVE_K,
    raw_authority_counts: Optional[Dict[str, int]] = None,
    reserve_bg_scope: Optional[str] = None,
    reserve_bg_lang_shortage: Optional[str] = None,
    reserve_cross_lang_floor_dense: Optional[float] = None,
    reserve_gate: Optional[str] = None,
    reserve_ce_threshold_logit: Optional[float] = None,
    reserve_ce_max_candidates_per_layer: Optional[int] = None,
    reserve_ce_max_candidates_total: Optional[int] = None,
    reserve_ce_model_path: Optional[str] = None,
    reserve_min_net_body_chars: Optional[int] = None,
) -> str:
    stamp = now_str()
    iso_now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    auth_counts = _build_authority_counts(new_chunks)
    raw_auth_counts = raw_authority_counts if raw_authority_counts is not None else dict(auth_counts)
    layer_counts = _build_layer_counts(raw_auth_counts, auth_counts)
    index_mode = "hybrid" if mode == "hybrid" else "bm25_only"
    raw_total = total_chunks_raw if total_chunks_raw is not None else (len(new_chunks) + dedup_collapsed_chunks)
    eff_weights = dict(DEFAULT_AUTHORITY_WEIGHTS)
    if authority_weights:
        eff_weights.update({str(k): float(v) for k, v in authority_weights.items()})
    new_meta = {
        "schema_version": SCHEMA_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "mode": mode,
        "index_mode": index_mode,
        "dedup_mode": dedup_mode,
        "built": built_stamp or stamp,
        "updated": stamp,
        "model": profile.model_name if mode == "hybrid" else "bm25-only",
        "chunks": len(new_chunks),
        "files": file_count,
        "hashes": hashes,
        "type_counts": dict(Counter(c["type"] for c in new_chunks)),
        "kind_counts": dict(Counter(c["kind"] for c in new_chunks)),
        "authority_counts": auth_counts,
    }
    avg_chars = round(sum(len(c["text"]) for c in new_chunks) / len(new_chunks)) if new_chunks else 0
    index_meta = {
        "schema_version": SCHEMA_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "built_at": iso_now,
        "index_mode": index_mode,
        "dedup_mode": dedup_mode,
        "authority_weights": eff_weights,
        "reserve_k": reserve_k,
        "reserve_bg_scope": reserve_bg_scope,
        "reserve_bg_lang_shortage": reserve_bg_lang_shortage,
        "reserve_cross_lang_floor_dense": reserve_cross_lang_floor_dense,
        "reserve_gate": reserve_gate,
        "reserve_ce_threshold_logit": reserve_ce_threshold_logit,
        "reserve_ce_max_candidates_per_layer": reserve_ce_max_candidates_per_layer,
        "reserve_ce_max_candidates_total": reserve_ce_max_candidates_total,
        "reserve_ce_model_path": reserve_ce_model_path,
        "reserve_min_net_body_chars": reserve_min_net_body_chars,
        "model_profile": profile.to_meta_dict(resolved_onnx_path) if mode == "hybrid" else None,
        "layer_counts": layer_counts,
        "corpus_stats": {
            "total_files": file_count,
            "total_chunks_raw": raw_total,
            "total_chunks_indexed": len(new_chunks),
            "dedup_collapsed_chunks": dedup_collapsed_chunks,
            "empty_files_skipped": empty_files_skipped,
            "avg_chunk_chars": avg_chars,
            "authority_counts": auth_counts,
        },
    }
    (idx_dir / "chunks.json").write_text(json.dumps(new_chunks, ensure_ascii=False), encoding="utf-8")
    emb_path = idx_dir / "embeddings.npy"
    if mode == "hybrid" and new_emb is not None:
        import numpy as np
        np.save(emb_path, new_emb)
    elif emb_path.exists():
        emb_path.unlink()
    (idx_dir / "meta.json").write_text(json.dumps(new_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (idx_dir / "index_meta.json").write_text(json.dumps(index_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return stamp


def _format_authority_counts(counts: Dict[str, int]) -> str:
    keys = ["canonical", "ephemeral", "derived", "archived"]
    for k in sorted(counts):
        if k not in keys:
            keys.append(k)
    return " ".join(f"{k}={counts.get(k, 0)}" for k in keys)


def cmd_update(
    root: Path,
    corpus_cfg: Path,
    idx_dir: Path,
    model_dir: Path,
    inventory_path: Optional[Path],
    target_file: Optional[str] = None,
    no_embed: bool = False,
    mode: str = "hybrid",
    profile: Optional[ModelProfile] = None,
    stub_embed: bool = False,
    print_output: bool = True,
    dedup_mode: Optional[str] = None,
) -> None:
    t0 = time.time()
    idx_dir.mkdir(parents=True, exist_ok=True)
    if profile is None:
        profile = BUILTIN_PROFILES[DEFAULT_PROFILE_ID]
    eff_mode = "bm25" if no_embed else mode

    items, global_resolvers, has_explicit = load_corpus_config(corpus_cfg, root)
    corpus_settings = load_corpus_settings(corpus_cfg)
    eff_dedup = dedup_mode or corpus_settings.get("dedup") or DEFAULT_DEDUP_MODE
    tiebreak = corpus_settings.get("dedup_tiebreak") or "auto"
    cfg_weights = corpus_settings.get("authority_weights")
    cfg_reserve_k = int(corpus_settings.get("reserve_k") or DEFAULT_RESERVE_K)
    cfg_bg_scope = corpus_settings.get("reserve_bg_scope")
    cfg_bg_shortage = corpus_settings.get("reserve_bg_lang_shortage")
    cfg_cross_floor = corpus_settings.get("reserve_cross_lang_floor_dense")
    cfg_reserve_gate = corpus_settings.get("reserve_gate")
    cfg_ce_thresh = corpus_settings.get("reserve_ce_threshold_logit")
    cfg_ce_max_per_layer = corpus_settings.get("reserve_ce_max_candidates_per_layer")
    cfg_ce_max_total = corpus_settings.get("reserve_ce_max_candidates_total")
    cfg_ce_model_path = corpus_settings.get("reserve_ce_model_path")
    cfg_min_net_body = corpus_settings.get("reserve_min_net_body_chars")

    resolver = AuthorityResolverPipeline(
        root=root,
        global_resolvers=global_resolvers,
        has_explicit_resolvers=has_explicit,
        legacy_inventory_path=inventory_path,
    )
    archived_slugs = resolver.legacy_archived_slugs

    embdr = init_embedder(model_dir, profile, eff_mode, stub_embed=stub_embed)
    actual_mode = "hybrid" if embdr is not None else "bm25"
    resolved_onnx = getattr(embdr, "resolved_onnx_path", None)

    meta, chunks, emb = (None, None, None)
    if (idx_dir / "meta.json").exists():
        meta, chunks, emb = load_index(idx_dir, load_emb=(actual_mode == "hybrid"), fail_on_missing_emb=False)
    schema_ok = bool(
        meta
        and meta.get("schema_version") == SCHEMA_VERSION
        and meta.get("chunker_version") == CHUNKER_VERSION
    )

    if target_file and schema_ok and (actual_mode == "bm25" or emb is not None):
        rel_target = resolve_rel(target_file, root)
        root_resolved = root.resolve()
        match = next(((f, s) for f, s in items if str(f.resolve().relative_to(root_resolved)) == rel_target), None)
        keep_idx = [i for i, c in enumerate(chunks) if c["file"] != rel_target]
        raw_chunks = [chunks[i] for i in keep_idx]
        emb_cache: Dict[Tuple[str, int, str], Any] = {}
        if actual_mode == "hybrid" and emb is not None:
            for i in keep_idx:
                c = chunks[i]
                emb_cache[(c["file"], int(c["line"]), compute_dedup_hash(c["text"], "exact"))] = emb[i]
        hashes = dict(meta.get("hashes", {}))
        n_chunks = 0
        if match:
            f, src = match
            hashes[rel_target] = hashlib.sha256(f.read_bytes()).hexdigest()
            cs = chunk_file(f, src, root, archived_slugs, resolver=resolver)
            n_chunks = len(cs)
            raw_chunks.extend(cs)
        else:
            hashes.pop(rel_target, None)

        raw_auth_counts = _build_authority_counts(raw_chunks)
        deduped_chunks, _, collapsed = deduplicate_chunks(raw_chunks, dedup_mode=eff_dedup, tiebreak=tiebreak)
        new_emb = None
        if embdr is not None:
            import numpy as np
            rows_out: List[Any] = [None] * len(deduped_chunks)
            to_embed_idx: List[int] = []
            for idx_c, c in enumerate(deduped_chunks):
                ckey = (c["file"], int(c["line"]), compute_dedup_hash(c["text"], "exact"))
                if ckey in emb_cache:
                    rows_out[idx_c] = emb_cache[ckey]
                else:
                    to_embed_idx.append(idx_c)
            if to_embed_idx:
                embs_new = embdr.embed([profile.passage_prefix + deduped_chunks[i]["text"] for i in to_embed_idx])
                for j, i in enumerate(to_embed_idx):
                    rows_out[i] = embs_new[j]
            new_emb = np.vstack(rows_out).astype(np.float32) if rows_out else np.zeros((0, profile.dim), dtype=np.float32)

        stamp = save_index(
            idx_dir, deduped_chunks, new_emb, hashes, len(items), meta["built"],
            actual_mode, profile, resolved_onnx_path=resolved_onnx,
            total_chunks_raw=len(raw_chunks), dedup_collapsed_chunks=collapsed,
            dedup_mode=eff_dedup, authority_weights=cfg_weights, reserve_k=cfg_reserve_k,
            raw_authority_counts=raw_auth_counts,
            reserve_bg_scope=cfg_bg_scope,
            reserve_bg_lang_shortage=cfg_bg_shortage,
            reserve_cross_lang_floor_dense=cfg_cross_floor,
            reserve_gate=cfg_reserve_gate,
            reserve_ce_threshold_logit=cfg_ce_thresh,
            reserve_ce_max_candidates_per_layer=cfg_ce_max_per_layer,
            reserve_ce_max_candidates_total=cfg_ce_max_total,
            reserve_ce_model_path=cfg_ce_model_path,
            reserve_min_net_body_chars=cfg_min_net_body,
        )
        auth_counts = _build_authority_counts(deduped_chunks)
        if print_output:
            print(f"update --file {rel_target} [{actual_mode}]: chunks={len(deduped_chunks)} (raw={len(raw_chunks)}, collapsed={collapsed}) updated_chunks={n_chunks} "
                  f"in {time.time() - t0:.2f}s; index updated {stamp}")
            print(f"authority_counts: {_format_authority_counts(auth_counts)}")
        return

    root_resolved = root.resolve()
    hashes = {str(f.resolve().relative_to(root_resolved)): hashlib.sha256(f.read_bytes()).hexdigest() for f, _ in items}
    old_hashes = meta.get("hashes", {}) if schema_ok else {}

    emb_cache_full: Dict[Tuple[str, int, str], Any] = {}
    if schema_ok and chunks is not None and (actual_mode == "bm25" or (emb is not None and meta.get("mode") == "hybrid")):
        for i, c in enumerate(chunks):
            rel = c["file"]
            if old_hashes.get(rel) == hashes.get(rel) and emb is not None:
                emb_cache_full[(rel, int(c["line"]), compute_dedup_hash(c["text"], "exact"))] = emb[i]

    raw_chunks = []
    n_updated, empty_skipped, changed_files = 0, 0, 0
    for f, src in items:
        rel = str(f.resolve().relative_to(root_resolved))
        is_unchanged = schema_ok and old_hashes.get(rel) == hashes.get(rel)
        if not is_unchanged:
            changed_files += 1
        cs = chunk_file(f, src, root, archived_slugs, resolver=resolver)
        if not cs:
            empty_skipped += 1
        if not is_unchanged:
            n_updated += len(cs)
        raw_chunks.extend(cs)

    raw_auth_counts_full = _build_authority_counts(raw_chunks)
    deduped_chunks, _, collapsed = deduplicate_chunks(raw_chunks, dedup_mode=eff_dedup, tiebreak=tiebreak)
    new_emb = None
    if embdr is not None:
        import numpy as np
        rows_out_full: List[Any] = [None] * len(deduped_chunks)
        miss_idx: List[int] = []
        for idx_c, c in enumerate(deduped_chunks):
            ckey = (c["file"], int(c["line"]), compute_dedup_hash(c["text"], "exact"))
            if ckey in emb_cache_full:
                rows_out_full[idx_c] = emb_cache_full[ckey]
            else:
                miss_idx.append(idx_c)
        if miss_idx:
            embs_miss = embdr.embed([profile.passage_prefix + deduped_chunks[i]["text"] for i in miss_idx])
            for j, i in enumerate(miss_idx):
                rows_out_full[i] = embs_miss[j]
        new_emb = np.vstack(rows_out_full).astype(np.float32) if rows_out_full else np.zeros((0, profile.dim), dtype=np.float32)

    stamp = save_index(
        idx_dir, deduped_chunks, new_emb, hashes, len(items),
        meta["built"] if schema_ok else None, actual_mode, profile,
        resolved_onnx_path=resolved_onnx, empty_files_skipped=empty_skipped,
        total_chunks_raw=len(raw_chunks), dedup_collapsed_chunks=collapsed,
        dedup_mode=eff_dedup, authority_weights=cfg_weights, reserve_k=cfg_reserve_k,
        raw_authority_counts=raw_auth_counts_full,
        reserve_bg_scope=cfg_bg_scope,
        reserve_bg_lang_shortage=cfg_bg_shortage,
        reserve_cross_lang_floor_dense=cfg_cross_floor,
        reserve_gate=cfg_reserve_gate,
        reserve_ce_threshold_logit=cfg_ce_thresh,
        reserve_ce_max_candidates_per_layer=cfg_ce_max_per_layer,
        reserve_ce_max_candidates_total=cfg_ce_max_total,
        reserve_ce_model_path=cfg_ce_model_path,
        reserve_min_net_body_chars=cfg_min_net_body,
    )
    auth_counts = _build_authority_counts(deduped_chunks)
    if print_output:
        print(f"update [{actual_mode}]: files={len(items)} chunks={len(deduped_chunks)} (raw={len(raw_chunks)}, collapsed={collapsed}) "
              f"updated_chunks={n_updated} (changed/new files={changed_files}) "
              f"in {time.time() - t0:.2f}s; index updated {stamp}")
        print(f"authority_counts: {_format_authority_counts(auth_counts)}")


def tokens(text: str) -> List[str]:
    t = text.lower()
    out = WORD.findall(t)
    for run in JA.findall(t):
        out += [run[i:i + 2] for i in range(len(run) - 1)]
        out += [run[i:i + 3] for i in range(len(run) - 2)]
    return out


def _compute_bm25_stats(chunks: List[Dict[str, Any]]) -> Tuple[List[Counter[str]], List[int], float, Dict[str, float]]:
    docs = [tokens(c["text"]) for c in chunks]
    n = len(docs)
    if n == 0:
        return [], [], 1.0, {}
    dl = [len(d) for d in docs]
    avgdl = (sum(dl) / n) or 1.0
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    tf = [Counter(d) for d in docs]
    return tf, dl, avgdl, idf


def bm25_scores(
    chunks: List[Dict[str, Any]],
    q: str,
    subset_indices: Optional[List[int]] = None,
    bm25_stats: Optional[Tuple[List[Counter[str]], List[int], float, Dict[str, float]]] = None,
) -> List[float]:
    if not chunks:
        return []
    tf, dl, avgdl, idf = bm25_stats if bm25_stats is not None else _compute_bm25_stats(chunks)
    indices = subset_indices if subset_indices is not None else list(range(len(chunks)))
    k1, b = 1.5, 0.75
    scores = [0.0] * len(indices)
    q_toks = set(tokens(q))
    for t in q_toks:
        if t not in idf:
            continue
        t_idf = idf[t]
        for pos, doc_idx in enumerate(indices):
            f = tf[doc_idx].get(t, 0)
            if f:
                scores[pos] += t_idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl[doc_idx] / avgdl))
    return scores


def rrf(rank_lists: List[List[int]], k: int = 60) -> List[Tuple[int, float]]:
    score: Dict[int, float] = {}
    for rl in rank_lists:
        for r, i in enumerate(rl):
            score[int(i)] = score.get(int(i), 0.0) + 1.0 / (k + r + 1)
    return sorted(score.items(), key=lambda x: -x[1])


def score_candidates(
    chunks: List[Dict[str, Any]],
    emb: Any,
    q: str,
    cand: List[int],
    embdr: Optional[Any],
    profile: ModelProfile,
    qv: Any = None,
    bm25_stats: Optional[Tuple[List[Counter[str]], List[int], float, Dict[str, float]]] = None,
    authority_weights: Optional[Dict[str, float]] = None,
    return_raw_signals: bool = False,
) -> Any:
    if not cand:
        return ([], {}, {}) if return_raw_signals else []
    b_scores = bm25_scores(chunks, q, subset_indices=cand, bm25_stats=bm25_stats)
    bm25_map = {cand[j]: b_scores[j] for j in range(len(cand))}
    br = [cand[j] for j in sorted(range(len(cand)), key=lambda j: -b_scores[j])]
    dense_map: Dict[int, float] = {}

    if embdr is not None and emb is not None:
        import numpy as np
        if qv is None:
            qv = embdr.embed([profile.query_prefix + q])
        dots = emb[cand] @ qv[0]
        if not profile.normalize_embeddings:
            q_norm = max(float(np.linalg.norm(qv[0])), 1e-12)
            d_norms = np.maximum(np.linalg.norm(emb[cand], axis=1), 1e-12)
            cos_vals = dots / (d_norms * q_norm)
        else:
            cos_vals = dots
        dense_map = {cand[j]: float(cos_vals[j]) for j in range(len(cand))}
        vr = [cand[j] for j in np.argsort(-cos_vals)]
        scored = rrf([br, vr])
    else:
        # BM25-only: preserve RRF-scale score for positive matches, 0.0 for non-matching chunks
        pos_br = [cand[j] for j in sorted(range(len(cand)), key=lambda j: -b_scores[j]) if b_scores[j] > 0]
        scored = rrf([pos_br]) if pos_br else []
        seen = {i for i, _ in scored}
        scored.extend((i, 0.0) for i in br if i not in seen)

    if authority_weights:
        # Multiplicative authority weighting ("本体が正"): no additive bias
        scored = sorted(
            ((i, s * float(authority_weights.get(chunks[i].get("authority", "canonical"), 1.0))) for i, s in scored),
            key=lambda x: -x[1],
        )

    if return_raw_signals:
        return scored, bm25_map, dense_map
    return scored


def norm_target(t: str, corpus_files: set[str]) -> Optional[str]:
    t = t.split("#")[0].strip().strip("<>")
    if not t or "://" in t:
        return None
    if t.startswith("~/"):
        t = t[2:]
    t = t.lstrip("/")
    return t if t in corpus_files else None


def build_graph(chunks: List[Dict[str, Any]], allowed_files: set[str], map_path: Optional[Path]) -> Dict[str, set[str]]:
    texts: Dict[str, str] = {}
    for c in chunks:
        if c["file"] in allowed_files:
            texts[c["file"]] = texts.get(c["file"], "") + "\n" + c["text"]
    per: Dict[str, set[frozenset[str]]] = {"links": set(), "mentions": set(), "map": set()}
    for rel, text in texts.items():
        for t in LINK.findall(text):
            r = norm_target(t, allowed_files)
            if r and r != rel:
                per["links"].add(frozenset((rel, r)))
        for m in MENTION.findall(text):
            if m != rel and m in allowed_files:
                per["mentions"].add(frozenset((rel, m)))
    if map_path and map_path.is_file():
        for line in map_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("|") or "---" in line:
                continue
            tg = {r for t in LINK.findall(line) if (r := norm_target(t, allowed_files))}
            for a in tg:
                per["map"].update(frozenset((a, b)) for b in tg - {a})
    graph: Dict[str, set[str]] = {}
    for edges in per.values():
        for e in edges:
            a, b = tuple(e)
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)
    return graph


def expand_results(
    fused: List[Tuple[int, float]],
    chunks: List[Dict[str, Any]],
    cand_set: set[int],
    top: int,
    map_path: Optional[Path],
) -> List[Tuple[int, float, Optional[str]]]:
    allowed_files = {chunks[i]["file"] for i in cand_set}
    graph = build_graph(chunks, allowed_files, map_path)
    scores = dict(fused)
    seeds = fused[:5]
    seed_files = {chunks[i]["file"] for i, _ in seeds}
    shown = fused[:top]
    shown_idxs = {i for i, _ in shown}
    cand: Dict[int, Tuple[float, str]] = {}
    for i, _ in seeds:
        src = chunks[i]["file"]
        for nf in graph.get(src, ()):
            if nf in seed_files:
                continue
            best = max((j for j in cand_set if chunks[j]["file"] == nf),
                       key=lambda j: scores.get(j, 0.0), default=None)
            if best is None or best in shown_idxs or scores.get(best, 0.0) <= 0:
                continue
            if best not in cand or scores[best] > cand[best][0]:
                cand[best] = (scores[best], src)
    merged: List[Tuple[int, float, Optional[str]]] = [(i, s, None) for i, s in shown]
    merged += [(j, sc * EXPAND_DECAY, src) for j, (sc, src) in cand.items()]
    merged.sort(key=lambda x: -x[1])
    return merged


def extract_quotes(q: str) -> List[str]:
    return [a or b for a, b in QUOTED_RE.findall(q) if (a or b).strip()]


def _parse_include_authorities(
    include_authority: Optional[List[str]],
    include_archived: bool,
    include_derived: bool,
) -> set[str]:
    out: set[str] = set()
    for item in include_authority or []:
        for part in item.split(","):
            name = part.strip()
            if name:
                out.add(name)
    if include_archived:
        out.add("archived")
    if include_derived:
        out.add("derived")
    return out


def _verify_index_invariants(
    idx_dir: Path,
    index_meta: Dict[str, Any],
    profile: ModelProfile,
    search_mode: str,
) -> None:
    idx_mode = index_meta.get("index_mode", "hybrid")
    if search_mode == "hybrid" and idx_mode != "hybrid":
        raise ModelLoadError(
            f"ERROR: Index '{idx_dir}' was built with index_mode='{idx_mode}', "
            f"cannot run hybrid search.\n"
            f"Resolution: rebuild with `memory_search.py --index-dir {idx_dir} --profile {profile.profile_id} update`, "
            f"or pass `--mode bm25` to search in BM25-only mode."
        )
    if search_mode == "hybrid":
        idx_prof = index_meta.get("model_profile") or {}
        mismatches = []
        for field_name in ("model_name", "dim", "query_prefix", "passage_prefix"):
            expected = getattr(profile, field_name)
            actual = idx_prof.get(field_name)
            if actual != expected:
                mismatches.append(f"  - {field_name}: index={actual!r}, current_profile={expected!r}")
        if mismatches:
            raise ModelLoadError(
                f"ERROR: ModelProfile mismatch against '{idx_dir / 'index_meta.json'}' "
                f"(index profile_id={idx_prof.get('profile_id')!r}, current={profile.profile_id!r}):\n"
                + "\n".join(mismatches)
                + f"\nResolution: rebuild the index with `memory_search.py --index-dir {idx_dir} --profile {profile.profile_id} update` "
                + f"or pass `--profile {idx_prof.get('profile_id')}`."
            )


def _compute_median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return (float(s[mid - 1]) + float(s[mid])) / 2.0


def _compute_trimmed_mean(values: List[float], trim_ratio: float = 0.20) -> Optional[float]:
    """Compute central trimmed mean (default: drop top 20% and bottom 20%)."""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    n = len(s)
    k = int(n * trim_ratio)
    trimmed = s[k:n - k] if (n - 2 * k) > 0 else s
    return sum(trimmed) / len(trimmed)


def _evaluate_reserve_gate(
    d_val: Optional[float],
    b_val: float,
    bg_p50_all: Optional[float],
    bg_sample_size_all: int,
    is_hybrid: bool,
    profile: ModelProfile,
    cand_lang: str = "other",
    bg_p50_lang: Optional[float] = None,
    bg_sample_lang: int = 0,
    reserve_bg_scope: str = DEFAULT_RESERVE_BG_SCOPE,
    reserve_bg_lang_shortage: str = DEFAULT_RESERVE_BG_SHORTAGE,
    reserve_cross_lang_floor_dense: Optional[float] = DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE,
    is_cross_lingual: bool = False,
) -> Tuple[bool, str, str, Optional[float], Optional[float]]:
    """Evaluate D17/D18 reserve gate with language-matched trimmed-mean background.

    Returns (passed, gate_result, bg_mode, effective_bg_p50, applied_floor_dense).
    """
    if not is_hybrid:
        if b_val > 0.0 and b_val >= profile.floor_bm25:
            return True, "pass_lexical", "bm25_only", None, None
        if b_val <= 0.0:
            return False, "drop_no_lexical", "bm25_only", None, None
        return False, "drop_bm25_below_floor", "bm25_only", None, None

    assert d_val is not None
    if reserve_bg_scope == "all" or cand_lang == "other":
        bg_mode = "all_other"
        eff_bg_p50 = bg_p50_all
        margin_ok = (
            bg_sample_size_all < profile.reserve_bg_min_chunks
            or (bg_p50_all is not None and (d_val - bg_p50_all) >= profile.reserve_bg_margin)
        )
    elif bg_sample_lang >= profile.reserve_bg_min_chunks:
        bg_mode = "path_a_lang"
        eff_bg_p50 = bg_p50_lang
        margin_ok = bg_p50_lang is not None and (d_val - bg_p50_lang) >= profile.reserve_bg_margin
    elif reserve_bg_lang_shortage == "high_floor_only":
        bg_mode = "shortage_high_floor_only"
        eff_bg_p50 = None
        margin_ok = (
            reserve_cross_lang_floor_dense is None
            or d_val >= reserve_cross_lang_floor_dense
        )
    else:
        bg_mode = "shortage_fallback_all"
        eff_bg_p50 = bg_p50_all
        margin_ok = (
            bg_sample_size_all < profile.reserve_bg_min_chunks
            or (bg_p50_all is not None and (d_val - bg_p50_all) >= profile.reserve_bg_margin)
        )

    if d_val < profile.floor_dense:
        return False, "drop_below_floor", bg_mode, eff_bg_p50, profile.floor_dense

    if not margin_ok:
        req_floor = (
            reserve_cross_lang_floor_dense
            if (bg_mode == "shortage_high_floor_only" and reserve_cross_lang_floor_dense is not None)
            else profile.floor_dense
        )
        return False, "drop_margin", bg_mode, eff_bg_p50, req_floor

    lexical_ok = (b_val >= profile.floor_bm25) if profile.floor_bm25 > 0.0 else (b_val > 0.0)
    if lexical_ok:
        req_floor = (
            reserve_cross_lang_floor_dense
            if (bg_mode == "shortage_high_floor_only" and reserve_cross_lang_floor_dense is not None)
            else profile.floor_dense
        )
        return True, "pass_lexical", bg_mode, eff_bg_p50, req_floor

    if reserve_cross_lang_floor_dense is not None:
        if d_val >= reserve_cross_lang_floor_dense:
            return True, "pass_high_dense", bg_mode, eff_bg_p50, reserve_cross_lang_floor_dense
        return False, "drop_high_floor", bg_mode, eff_bg_p50, reserve_cross_lang_floor_dense

    return False, "drop_no_lexical", bg_mode, eff_bg_p50, profile.floor_dense


def _filter_authority_candidates(
    chunks: List[Dict[str, Any]],
    target_auth: str,
    kind_filter: Optional[str],
    type_filter: Optional[str],
) -> List[int]:
    cand_b: List[int] = []
    for i, c in enumerate(chunks):
        if c.get("authority", "canonical") != target_auth:
            continue
        kind = c.get("kind") or c.get("type", "memory")
        if kind_filter and kind != kind_filter:
            continue
        if type_filter:
            target_kind = TYPE_TO_KIND.get(type_filter, type_filter)
            if kind != target_kind and c.get("type") != type_filter:
                continue
        cand_b.append(i)
    return cand_b


def validate_ce_model_dir(model_path: Optional[str]) -> Tuple[Path, Path]:
    """Fail-fast validation of local Cross-Encoder model directory and required files."""
    if not model_path or not str(model_path).strip():
        raise ModelLoadError(
            "ERROR: reserve_gate='cross_encoder' requires reserve_ce_model_path to be configured "
            "(no silent fallback to dense)."
        )
    mdir = Path(str(model_path)).expanduser()
    onnx_path = mdir / CE_ONNX_REL_PATH
    tok_path = mdir / CE_TOKENIZER_REL_PATH
    missing: List[str] = []
    if not mdir.is_dir():
        missing.append(f"model directory '{mdir}' does not exist")
    else:
        if not onnx_path.is_file():
            missing.append(f"missing '{onnx_path}'")
        if not tok_path.is_file():
            missing.append(f"missing '{tok_path}'")
    if missing:
        raise ModelLoadError(
            f"ERROR: Cross-Encoder model check failed ({'; '.join(missing)}). "
            f"Local assets only (no download); no silent fallback to dense."
        )
    return onnx_path, tok_path


class CrossEncoderReranker:
    """Lazy-loading local ONNX Cross-Encoder reranker (INT8 bge-reranker-v2-m3)."""

    def __init__(self, model_path: str) -> None:
        self.onnx_path, self.tok_path = validate_ce_model_dir(model_path)
        self.model_dir = Path(model_path).expanduser()
        self._session: Any = None
        self._tokenizer: Any = None
        self._input_names: List[str] = []
        self._output_names: List[str] = []
        self.load_ms: float = 0.0

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        t0 = time.perf_counter()
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as e:
            raise ModelLoadError(
                f"ERROR: Cross-Encoder requires onnxruntime and tokenizers: {e}. "
                f"No silent fallback to dense."
            ) from e
        try:
            tok = Tokenizer.from_file(str(self.tok_path))
            tok.enable_truncation(max_length=CE_MAX_TOKENS, strategy="only_second")
            opts = ort.SessionOptions()
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            sess = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        except Exception as e:
            raise ModelLoadError(
                f"ERROR: Failed to load Cross-Encoder session from '{self.model_dir}': {e}. "
                f"No silent fallback to dense."
            ) from e
        self._tokenizer = tok
        self._session = sess
        self._input_names = [inp.name for inp in sess.get_inputs()]
        self._output_names = [out.name for out in sess.get_outputs()]
        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    def score_pairs(self, query: str, texts: List[str]) -> Tuple[List[float], float]:
        """Score (query, text) pairs and return (logits, infer_ms). Fails fast on error or NaN/Inf."""
        if not texts:
            return [], 0.0
        self._ensure_loaded()
        import numpy as np

        t0 = time.perf_counter()
        logits: List[float] = []
        for txt in texts:
            try:
                enc = self._tokenizer.encode(query, txt)
                ids = np.array([enc.ids], dtype=np.int64)
                mask = np.array([enc.attention_mask], dtype=np.int64)
                feed: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self._input_names:
                    feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
                out = self._session.run(self._output_names, feed)
                logit = float(np.asarray(out[0]).reshape(-1)[0])
            except Exception as e:
                raise ModelLoadError(
                    f"ERROR: Cross-Encoder inference failed: {e}. No silent fallback to dense."
                ) from e
            if not math.isfinite(logit):
                raise ModelLoadError(
                    f"ERROR: Cross-Encoder produced non-finite logit ({logit}). "
                    f"No silent fallback to dense."
                )
            logits.append(logit)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return logits, infer_ms


def _check_migration_guard(
    profile: ModelProfile,
    eff_cross_floor: Optional[float],
) -> Tuple[bool, List[str]]:
    """Detect relaxed dense settings that must be overridden in cross_encoder mode."""
    reasons: List[str] = []
    if profile.reserve_bg_margin < DEFAULT_RESERVE_BG_MARGIN:
        reasons.append(
            f"reserve_bg_margin={profile.reserve_bg_margin} < {DEFAULT_RESERVE_BG_MARGIN}"
        )
    if eff_cross_floor is not None and eff_cross_floor < DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE:
        reasons.append(
            f"reserve_cross_lang_floor_dense={eff_cross_floor} < {DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE}"
        )
    return bool(reasons), reasons


def _select_ce_stage1_candidates(
    layer_scored_data: List[Tuple[str, List[Tuple[int, float]], Dict[int, float], Dict[int, float]]],
    chunks: List[Dict[str, Any]],
    main_adopted_ids: set[int],
    is_hybrid: bool,
    min_net_body_chars: int,
    max_per_layer: int,
    max_total: int,
) -> Dict[str, List[int]]:
    """Select Stage 1 CE candidates per layer: union of top dense & top BM25, net-body filtered, file cap 2."""
    per_layer: Dict[str, List[int]] = {}
    for req_auth, scored_b, b_map, d_map in layer_scored_data:
        rrf_rank = {idx: pos for pos, (idx, _) in enumerate(scored_b)}
        eligible = [
            idx for idx, _ in scored_b
            if idx not in main_adopted_ids
            and _net_body_nonws_chars(chunks[idx]["text"]) >= min_net_body_chars
        ]
        if not eligible or max_per_layer <= 0:
            per_layer[req_auth] = []
            continue
        bm25_sorted = sorted(eligible, key=lambda idx: (-b_map.get(idx, 0.0), rrf_rank[idx]))
        dense_sorted = (
            sorted(eligible, key=lambda idx: (-d_map.get(idx, -1.0), rrf_rank[idx]))
            if is_hybrid
            else []
        )
        picked: List[int] = []
        picked_set: set[int] = set()
        file_counts: Counter[str] = Counter()
        max_len = max(len(bm25_sorted), len(dense_sorted))
        for k in range(max_len):
            for seq in (dense_sorted, bm25_sorted):
                if k >= len(seq):
                    continue
                idx = seq[k]
                if idx in picked_set:
                    continue
                fpath = chunks[idx]["file"]
                if file_counts[fpath] >= 2:
                    continue
                picked.append(idx)
                picked_set.add(idx)
                file_counts[fpath] += 1
                if len(picked) >= max_per_layer:
                    break
            if len(picked) >= max_per_layer:
                break
        per_layer[req_auth] = picked

    # Enforce global max_total via round-robin across layers
    total = sum(len(v) for v in per_layer.values())
    if max_total >= 0 and total > max_total:
        capped: Dict[str, List[int]] = {auth: [] for auth in per_layer}
        pos = 0
        count = 0
        while count < max_total:
            progressed = False
            for auth, _, _, _ in layer_scored_data:
                cands = per_layer.get(auth, [])
                if pos < len(cands):
                    capped[auth].append(cands[pos])
                    count += 1
                    progressed = True
                    if count >= max_total:
                        break
            if not progressed:
                break
            pos += 1
        return capped
    return per_layer


def cmd_search(
    idx_dir: Path,
    model_dir: Path,
    map_path: Optional[Path],
    q: str,
    top: int,
    type_filter: Optional[str] = None,
    kind_filter: Optional[str] = None,
    include_archived: bool = False,
    include_derived: bool = False,
    include_authority: Optional[List[str]] = None,
    expand: bool = False,
    no_embed: bool = False,
    mode: str = "hybrid",
    profile: Optional[ModelProfile] = None,
    json_output: bool = False,
    stub_embed: bool = False,
    print_output: bool = True,
    explain: bool = False,
) -> Dict[str, Any]:
    if profile is None:
        profile = BUILTIN_PROFILES[DEFAULT_PROFILE_ID]
    eff_mode = "bm25" if no_embed else mode
    search_mode = "bm25_only" if eff_mode == "bm25" else "hybrid"

    if not (idx_dir / "meta.json").exists():
        raise ModelLoadError(f"no index yet in {idx_dir}: run `update` first")
    idx_meta_path = idx_dir / "index_meta.json"
    if not idx_meta_path.is_file():
        raise ModelLoadError(
            f"ERROR: missing index_meta.json in '{idx_dir}'. "
            f"Rebuild index with `update` to generate Phase 1 metadata."
        )
    index_meta = json.loads(idx_meta_path.read_text(encoding="utf-8"))
    _verify_index_invariants(idx_dir, index_meta, profile, search_mode)

    eff_reserve_gate = _validate_reserve_gate(
        index_meta.get("reserve_gate") or profile.reserve_gate,
        source_label="index_meta/profile",
    ) or DEFAULT_RESERVE_GATE
    eff_ce_threshold = float(
        index_meta["reserve_ce_threshold_logit"]
        if index_meta.get("reserve_ce_threshold_logit") is not None
        else profile.reserve_ce_threshold_logit
    )
    eff_ce_max_per_layer = int(
        index_meta["reserve_ce_max_candidates_per_layer"]
        if index_meta.get("reserve_ce_max_candidates_per_layer") is not None
        else profile.reserve_ce_max_candidates_per_layer
    )
    eff_ce_max_total = int(
        index_meta["reserve_ce_max_candidates_total"]
        if index_meta.get("reserve_ce_max_candidates_total") is not None
        else profile.reserve_ce_max_candidates_total
    )
    eff_ce_model_path = (
        index_meta.get("reserve_ce_model_path")
        or profile.reserve_ce_model_path
    )
    eff_min_net_body_chars = int(
        index_meta["reserve_min_net_body_chars"]
        if index_meta.get("reserve_min_net_body_chars") is not None
        else profile.reserve_min_net_body_chars
    )

    ce_reranker: Optional[CrossEncoderReranker] = None
    if eff_reserve_gate == "cross_encoder":
        ce_reranker = CrossEncoderReranker(eff_ce_model_path or "")

    embdr = init_embedder(model_dir, profile, eff_mode, stub_embed=stub_embed)
    meta, chunks, emb = load_index(
        idx_dir,
        load_emb=(search_mode == "hybrid"),
        fail_on_missing_emb=(search_mode == "hybrid"),
    )

    include_auths = _parse_include_authorities(include_authority, include_archived, include_derived)
    warnings: List[str] = []
    if search_mode == "bm25_only":
        warnings.append("WARNING: search_mode: bm25_only (dense embeddings disabled).")

    auth_counts = (
        index_meta.get("layer_counts", {}).get("indexed")
        or index_meta.get("corpus_stats", {}).get("authority_counts")
        or meta.get("authority_counts", {})
    )
    for req_auth in sorted(include_auths):
        if auth_counts.get(req_auth, 0) == 0:
            other_nonzero = [
                (k, v) for k, v in sorted(auth_counts.items())
                if k not in DEFAULT_AUTHORITIES and k not in include_auths and v > 0
            ]
            if other_nonzero:
                for ok, ov in other_nonzero:
                    warnings.append(
                        f"WARNING: requested authority '{req_auth}' has 0 chunks in index, "
                        f"while excluded authority '{ok}' has {ov} chunks. "
                        f"Check authority_resolver or use --include-authority {ok}."
                    )
            else:
                hint = "--include-archived" if (req_auth == "archived" and include_archived) else f"--include-authority {req_auth}"
                warnings.append(f"WARNING: requested authority '{req_auth}' has 0 chunks in index. {hint} has no effect.")

    if print_output:
        for w in warnings:
            print(w, file=sys.stderr)

    bm25_stats = _compute_bm25_stats(chunks)
    qv = embdr.embed([profile.query_prefix + q]) if (embdr is not None and emb is not None) else None
    auth_weights = dict(DEFAULT_AUTHORITY_WEIGHTS)
    if isinstance(index_meta.get("authority_weights"), dict):
        auth_weights.update({str(k): float(v) for k, v in index_meta["authority_weights"].items()})

    # Path A (Main search path): default authorities (canonical, ephemeral), excluding queue unless kind_filter is set
    cand_main = []
    for i, c in enumerate(chunks):
        kind = c.get("kind") or c.get("type", "memory")
        auth = c.get("authority", "canonical")
        if kind_filter:
            if kind != kind_filter:
                continue
        else:
            if kind == "queue":
                continue
            if auth not in DEFAULT_AUTHORITIES:
                continue
            if type_filter:
                target_kind = TYPE_TO_KIND.get(type_filter, type_filter)
                if kind != target_kind and c.get("type") != type_filter:
                    continue
        cand_main.append(i)

    fused_main, _, main_dense_map = score_candidates(
        chunks, emb, q, cand_main, embdr, profile,
        qv=qv, bm25_stats=bm25_stats, authority_weights=auth_weights,
        return_raw_signals=True,
    )
    is_hybrid = (embdr is not None and emb is not None)
    query_bucket = classify_lang_bucket(q)
    bg_sample_size = len(main_dense_map) if is_hybrid else 0
    bg_p50 = _compute_trimmed_mean(list(main_dense_map.values())) if is_hybrid else None
    main_dense_by_lang: Dict[str, List[float]] = {"cjk": [], "latin": [], "other": []}
    if is_hybrid:
        for idx_m, d_m in main_dense_map.items():
            bkt = chunks[idx_m].get("lang_bucket") or classify_lang_bucket(chunks[idx_m]["text"])
            main_dense_by_lang.setdefault(bkt, []).append(d_m)
    bg_sample_by_lang: Dict[str, int] = {k: len(v) for k, v in main_dense_by_lang.items()}
    bg_p50_by_lang: Dict[str, Optional[float]] = {
        k: (_compute_trimmed_mean(v) if (is_hybrid and v) else None)
        for k, v in main_dense_by_lang.items()
    }
    raw_scope = index_meta.get("reserve_bg_scope")
    raw_shortage = index_meta.get("reserve_bg_lang_shortage")
    raw_cross_floor = (
        index_meta["reserve_cross_lang_floor_dense"]
        if index_meta.get("reserve_cross_lang_floor_dense") is not None
        else index_meta.get("reserve_high_floor_dense")
    )
    n_scope, n_shortage, n_cross = _normalize_reserve_bg_settings(
        raw_scope, raw_shortage, raw_cross_floor, source_label="index_meta"
    )
    eff_bg_scope = n_scope or profile.reserve_bg_scope
    eff_bg_shortage = n_shortage or profile.reserve_bg_lang_shortage
    eff_cross_floor = (
        n_cross if n_cross is not None else profile.reserve_cross_lang_floor_dense
    )
    if eff_cross_floor is not None and eff_cross_floor < MIN_CROSS_LANG_FLOOR_DENSE:
        print(
            f"WARNING: reserve_cross_lang_floor_dense={eff_cross_floor} in profile '{profile.profile_id}' "
            f"is below {MIN_CROSS_LANG_FLOOR_DENSE:.2f}; clamping to {MIN_CROSS_LANG_FLOOR_DENSE:.2f}.",
            file=sys.stderr,
        )
        eff_cross_floor = MIN_CROSS_LANG_FLOOR_DENSE
    if search_mode == "bm25_only":
        # BM25 で一致しなかったチャンク（スコア 0）は結果に含めない。
        # 0 スコアのまま並べると「当たっていない」ことが分からなくなるため。
        fused_main = [(i, s) for i, s in fused_main if s > 0]
    if expand:
        results_main = expand_results(fused_main, chunks, set(cand_main), top, map_path)
    else:
        results_main = [(i, s, None) for i, s in fused_main]

    quotes = extract_quotes(q)
    boosted: List[Tuple[int, float, Optional[str]]] = []
    if quotes:
        score_map = dict(fused_main)
        q_low = [p.lower() for p in quotes]
        hits = [i for i in cand_main if any(p in chunks[i]["text"].lower() for p in q_low)]
        hits.sort(key=lambda i: (-sum(p in chunks[i]["text"].lower() for p in q_low),
                                 -score_map.get(i, 0.0)))
        for i in hits:
            if len(boosted) >= 2:
                break
            # BM25-only ではスコア 0 のチャンクを結果に含めない（引用一致でも同じ。
            # score_candidates が 0.0 を返すのは予約枠ゲートの評価・explain 件数の
            # ためで、表示経路（メイン／引用ブースト）ではここで落とす。
            # 予約枠は _evaluate_reserve_gate が b_val > 0 を要求済み）
            if search_mode == "bm25_only" and score_map.get(i, 0.0) <= 0:
                continue
            boosted.append((i, score_map.get(i, 0.0), None))

    seen_b = {b[0] for b in boosted}
    rest_main = [r for r in results_main if r[0] not in seen_b]

    # Path B (Independent per-authority search path with 2-pass relevance gate or CE OR-rescue)
    reserve_auths = sorted(a for a in include_auths if a not in DEFAULT_AUTHORITIES)
    reserve_k = min(int(index_meta.get("reserve_k") or DEFAULT_RESERVE_K), top)
    reserved_entries: List[Tuple[int, float, Optional[str]]] = []
    reserve_floor_stats: Optional[Dict[str, Any]] = None
    explain_layers: Dict[str, List[Dict[str, Any]]] = {}
    reserve_gate_effective = (
        "skipped_no_need" if eff_reserve_gate == "cross_encoder" else "dense"
    )
    reserve_ce_stats: Dict[str, Any] = {
        "evaluated_count": 0,
        "passed_count": 0,
        "load_ms": 0.0,
        "infer_ms": 0.0,
    }
    mg_active, mg_reasons = _check_migration_guard(profile, eff_cross_floor)
    if eff_reserve_gate == "cross_encoder" and mg_active:
        mg_msg = (
            "WARNING: migration_guard active in cross_encoder mode: "
            f"relaxed dense setting(s) detected ({', '.join(mg_reasons)}); "
            f"forcing v4 defaults (reserve_bg_margin={DEFAULT_RESERVE_BG_MARGIN}, "
            f"reserve_cross_lang_floor_dense={DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE}) "
            "for dense OR-branch."
        )
        warnings.append(mg_msg)
        if print_output:
            print(mg_msg, file=sys.stderr)

    dense_eval_profile = (
        replace(
            profile,
            reserve_bg_margin=DEFAULT_RESERVE_BG_MARGIN,
            reserve_cross_lang_floor_dense=(
                DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE
                if profile.reserve_cross_lang_floor_dense is not None
                else None
            ),
        )
        if eff_reserve_gate == "cross_encoder"
        else profile
    )
    dense_eval_cross_floor = (
        DEFAULT_RESERVE_CROSS_LANG_FLOOR_DENSE
        if (eff_reserve_gate == "cross_encoder" and eff_cross_floor is not None)
        else eff_cross_floor
    )

    if reserve_auths and reserve_k > 0:
        reserve_floor_stats = {
            "reserve_high_floor_dense": dense_eval_cross_floor,
            "reserve_bg_margin": dense_eval_profile.reserve_bg_margin,
            "reserve_bg_min_chunks": dense_eval_profile.reserve_bg_min_chunks,
            "reserve_bg_scope": eff_bg_scope,
            "reserve_bg_lang_shortage": eff_bg_shortage,
            "reserve_cross_lang_floor_dense": dense_eval_cross_floor,
            "migration_guard_active": bool(eff_reserve_gate == "cross_encoder" and mg_active),
            "migration_guard_reasons": mg_reasons if eff_reserve_gate == "cross_encoder" else [],
            "bg_stat_type": "trimmed_mean_20",
            "query_bucket": query_bucket,
            "bg_p50": round(bg_p50, 6) if bg_p50 is not None else None,
            "bg_p50_all": round(bg_p50, 6) if bg_p50 is not None else None,
            "bg_sample_size": bg_sample_size,
            "bg_p50_by_lang": {k: (round(v, 6) if v is not None else None) for k, v in bg_p50_by_lang.items()},
            "bg_sample_by_lang": dict(bg_sample_by_lang),
            "bg_margin_skipped": bool(is_hybrid and bg_sample_size < dense_eval_profile.reserve_bg_min_chunks),
            "evaluated": 0,
            "passed": 0,
            "pass1": 0,
            "pass2": 0,
            "ce_rescue": 0,
            "dropped": {
                "drop_below_floor": 0,
                "drop_no_lexical": 0,
                "drop_high_floor": 0,
                "drop_margin": 0,
                "drop_bm25_below_floor": 0,
            },
        }
        per_auth_qualified: Dict[str, List[Tuple[int, float, Optional[str]]]] = {}
        explain_limit = max(2, reserve_k, 5, eff_ce_max_per_layer if eff_reserve_gate == "cross_encoder" else 5)

        layer_scored_data: List[Tuple[str, List[Tuple[int, float]], Dict[int, float], Dict[int, float]]] = []
        for req_auth in reserve_auths:
            cand_b = _filter_authority_candidates(chunks, req_auth, kind_filter, type_filter)
            if not cand_b:
                if explain:
                    explain_layers[req_auth] = []
                continue
            scored_b, b_map, d_map = score_candidates(
                chunks, emb, q, cand_b, embdr, profile,
                qv=qv, bm25_stats=bm25_stats, return_raw_signals=True,
            )
            layer_scored_data.append((req_auth, scored_b, b_map, d_map))

        ce_logit_map: Dict[int, float] = {}
        stage1_sets: Dict[str, set[int]] = {}
        if eff_reserve_gate == "cross_encoder":
            main_adopted_ids = {i for i, _, _ in (boosted + rest_main)[:top]}
            stage1_by_layer = _select_ce_stage1_candidates(
                layer_scored_data, chunks, main_adopted_ids, is_hybrid,
                min_net_body_chars=eff_min_net_body_chars,
                max_per_layer=eff_ce_max_per_layer,
                max_total=eff_ce_max_total,
            )
            all_stage1_ids: List[int] = []
            for req_auth, _, _, _ in layer_scored_data:
                cids = stage1_by_layer.get(req_auth, [])
                stage1_sets[req_auth] = set(cids)
                all_stage1_ids.extend(cids)
            if not all_stage1_ids:
                reserve_gate_effective = "skipped_no_candidates"
            else:
                assert ce_reranker is not None
                reserve_gate_effective = "cross_encoder"
                ce_logits_list, ce_infer_ms = ce_reranker.score_pairs(
                    q, [chunks[idx]["text"] for idx in all_stage1_ids]
                )
                ce_logit_map = {idx: logit for idx, logit in zip(all_stage1_ids, ce_logits_list)}
                reserve_ce_stats = {
                    "evaluated_count": len(all_stage1_ids),
                    "passed_count": sum(1 for lg in ce_logits_list if lg >= eff_ce_threshold),
                    "load_ms": ce_reranker.load_ms,
                    "infer_ms": ce_infer_ms,
                }

        for req_auth, scored_b, b_map, d_map in layer_scored_data:
            intra_dense_by_lang: Dict[str, List[float]] = {}
            if is_hybrid:
                for idx_i, d_i in d_map.items():
                    bkt_i = chunks[idx_i].get("lang_bucket") or classify_lang_bucket(chunks[idx_i]["text"])
                    intra_dense_by_lang.setdefault(bkt_i, []).append(d_i)
            intra_p50_by_lang: Dict[str, Optional[float]] = {
                k: (_compute_median(v) if v else None) for k, v in intra_dense_by_lang.items()
            }
            qualified: List[Tuple[int, float, Optional[str]]] = []
            layer_explain_rows: List[Dict[str, Any]] = []
            layer_stage1 = stage1_sets.get(req_auth)
            for idx_b, sc_b in scored_b:
                in_stage1 = (layer_stage1 is not None and idx_b in layer_stage1)
                reserve_floor_stats["evaluated"] += 1
                b_val = b_map.get(idx_b, 0.0)
                d_val = d_map.get(idx_b, -1.0) if is_hybrid else None
                c_exp = chunks[idx_b]
                cand_lang = c_exp.get("lang_bucket") or classify_lang_bucket(c_exp["text"])
                is_cross_lingual = (query_bucket != cand_lang)
                cand_bg_sample_lang = bg_sample_by_lang.get(cand_lang, 0)
                cand_bg_p50_lang = bg_p50_by_lang.get(cand_lang)
                dense_passed, gate_result, bg_mode, eff_bg_p50, applied_floor = _evaluate_reserve_gate(
                    d_val, b_val, bg_p50, bg_sample_size, is_hybrid, dense_eval_profile,
                    cand_lang=cand_lang,
                    bg_p50_lang=cand_bg_p50_lang,
                    bg_sample_lang=cand_bg_sample_lang,
                    reserve_bg_scope=eff_bg_scope,
                    reserve_bg_lang_shortage=eff_bg_shortage,
                    reserve_cross_lang_floor_dense=dense_eval_cross_floor,
                    is_cross_lingual=is_cross_lingual,
                )
                ce_logit_val: Optional[float] = ce_logit_map.get(idx_b)
                ce_passed = (ce_logit_val is not None and ce_logit_val >= eff_ce_threshold)
                if eff_reserve_gate == "cross_encoder":
                    passed_floor = dense_passed or ce_passed
                    if dense_passed and ce_passed:
                        pass_reason = "both"
                    elif dense_passed:
                        pass_reason = "dense_only"
                    elif ce_passed:
                        pass_reason = "ce_rescue"
                    else:
                        pass_reason = "drop"
                else:
                    passed_floor = dense_passed
                    pass_reason = "dense_only" if dense_passed else "drop"

                if passed_floor:
                    reserve_floor_stats["passed"] += 1
                    if dense_passed:
                        if gate_result == "pass_lexical":
                            reserve_floor_stats["pass1"] += 1
                        elif gate_result == "pass_high_dense":
                            reserve_floor_stats["pass2"] += 1
                    elif ce_passed:
                        reserve_floor_stats["ce_rescue"] += 1
                    qualified.append((idx_b, sc_b, None))
                else:
                    reserve_floor_stats["dropped"][gate_result] = (
                        reserve_floor_stats["dropped"].get(gate_result, 0) + 1
                    )
                if explain and (
                    len(layer_explain_rows) < explain_limit
                    or (eff_reserve_gate == "cross_encoder" and (in_stage1 or passed_floor))
                ):
                    margin_val = (
                        round(d_val - eff_bg_p50, 6)
                        if (is_hybrid and d_val is not None and eff_bg_p50 is not None)
                        else None
                    )
                    intra_p50 = intra_p50_by_lang.get(cand_lang)
                    intra_margin_val = (
                        round(d_val - intra_p50, 6)
                        if (is_hybrid and d_val is not None and intra_p50 is not None)
                        else None
                    )
                    headroom_val = (
                        round(d_val - applied_floor, 6)
                        if (is_hybrid and d_val is not None and applied_floor is not None)
                        else None
                    )
                    layer_explain_rows.append({
                        "file": c_exp["file"],
                        "line": c_exp["line"],
                        "authority": c_exp.get("authority", "canonical"),
                        "rrf_score": round(float(sc_b), 6),
                        "dense": round(float(d_val), 6) if d_val is not None else None,
                        "bg_p50": round(float(eff_bg_p50), 6) if eff_bg_p50 is not None else None,
                        "margin": margin_val,
                        "bm25": round(float(b_val), 6),
                        "ce_logit": round(float(ce_logit_val), 6) if ce_logit_val is not None else None,
                        "pass_reason": pass_reason,
                        "gate_result": gate_result,
                        "passed": passed_floor,
                        "query_bucket": query_bucket,
                        "cand_bucket": cand_lang,
                        "cand_lang": cand_lang,
                        "is_cross_lingual": is_cross_lingual,
                        "bg_mode": bg_mode,
                        "bg_stat_type": "trimmed_mean_20" if is_hybrid else "bm25_only",
                        "bg_sample_lang": cand_bg_sample_lang,
                        "bg_p50_lang": round(float(cand_bg_p50_lang), 6) if cand_bg_p50_lang is not None else None,
                        "bg_p50_all": round(float(bg_p50), 6) if bg_p50 is not None else None,
                        "applied_floor_dense": round(float(applied_floor), 6) if applied_floor is not None else None,
                        "headroom": headroom_val,
                        "intra_bg_p50_lang": round(float(intra_p50), 6) if intra_p50 is not None else None,
                        "intra_margin": intra_margin_val,
                    })
            if explain:
                explain_layers[req_auth] = layer_explain_rows
            if qualified:
                per_auth_qualified[req_auth] = qualified

        # D1 allocation: ensure at least 1 per requested authority, then fill remaining up to reserve_k
        picked_reserve_ids: set[int] = set()
        first_pass: List[Tuple[int, float, Optional[str]]] = []
        overflow: List[Tuple[int, float, Optional[str]]] = []
        for req_auth in reserve_auths:
            q_list = per_auth_qualified.get(req_auth, [])
            if q_list:
                first_pass.append(q_list[0])
                overflow.extend(q_list[1:])
        first_pass.sort(key=lambda x: -x[1])
        for item in first_pass[:reserve_k]:
            reserved_entries.append(item)
            picked_reserve_ids.add(item[0])
        if len(reserved_entries) < reserve_k and overflow:
            overflow.sort(key=lambda x: -x[1])
            for item in overflow:
                if item[0] not in picked_reserve_ids:
                    reserved_entries.append(item)
                    picked_reserve_ids.add(item[0])
                    if len(reserved_entries) >= reserve_k:
                        break

    main_slots = max(0, top - len(reserved_entries))
    is_default = not (type_filter or kind_filter or include_auths)
    if is_default:
        file_cap = max(1, math.ceil(top / 2))
        file_counts = Counter(chunks[b[0]]["file"] for b in boosted)
        picked = list(boosted)
        skipped = []
        for r in rest_main:
            f = chunks[r[0]]["file"]
            if file_counts[f] < file_cap:
                picked.append(r)
                file_counts[f] += 1
                if len(picked) >= main_slots:
                    break
            else:
                skipped.append(r)
        if len(picked) < main_slots:
            picked.extend(skipped[:main_slots - len(picked)])
        main_selected = picked[:main_slots]
    else:
        main_selected = (boosted + rest_main)[:main_slots]

    final_with_via: List[Tuple[int, float, Optional[str], str]] = (
        [(i, s, via, "main") for i, s, via in main_selected]
        + [(i, s, via, "authority_reserve") for i, s, via in reserved_entries]
    )
    final_with_via.sort(key=lambda x: -x[1])
    final_with_via = final_with_via[:top]

    payload_results = []
    for rank, (i, s, via, matched_via) in enumerate(final_with_via, 1):
        c = chunks[i]
        kind = c.get("kind", c.get("type", "memory"))
        auth = c.get("authority", "canonical")
        item_payload: Dict[str, Any] = {
            "rank": rank,
            "score": round(float(s), 6),
            "file": c["file"],
            "line": c["line"],
            "kind": kind,
            "authority": auth,
            "matched_via": matched_via,
            "expanded_via": via,
            "text": c["text"],
        }
        if "duplicate_count" in c:
            item_payload["duplicate_count"] = c["duplicate_count"]
        payload_results.append(item_payload)

    excluded_non_empty_layers: Dict[str, int] = {
        str(k): int(v)
        for k, v in sorted(auth_counts.items())
        if k not in DEFAULT_AUTHORITIES and k not in include_auths and int(v) > 0
    }

    payload: Dict[str, Any] = {
        "meta": {
            "search_mode": search_mode,
            "index_mode": index_meta.get("index_mode"),
            "profile_id": profile.profile_id if search_mode == "hybrid" else None,
            "query": q,
            "top": top,
            "include_authorities": sorted(include_auths),
            "excluded_non_empty_layers": excluded_non_empty_layers,
            "reserve_gate_configured": eff_reserve_gate,
            "reserve_gate_effective": reserve_gate_effective,
            "reserve_ce_threshold_logit": eff_ce_threshold,
            "reserve_ce_stats": reserve_ce_stats,
            **({"reserve_floor_stats": reserve_floor_stats} if reserve_floor_stats is not None else {}),
        },
        "warnings": warnings,
        "results": payload_results,
    }
    if explain:
        payload["explain"] = {
            "bg_stat_type": "trimmed_mean_20" if is_hybrid else "bm25_only",
            "query_bucket": query_bucket,
            "bg_p50": round(float(bg_p50), 6) if bg_p50 is not None else None,
            "bg_p50_all": round(float(bg_p50), 6) if bg_p50 is not None else None,
            "bg_sample_size": bg_sample_size,
            "bg_p50_by_lang": {k: (round(v, 6) if v is not None else None) for k, v in bg_p50_by_lang.items()},
            "bg_sample_by_lang": dict(bg_sample_by_lang),
            "reserve_bg_scope": eff_bg_scope,
            "reserve_bg_lang_shortage": eff_bg_shortage,
            "reserve_cross_lang_floor_dense": eff_cross_floor,
            "reserve_candidates": explain_layers,
        }

    if not print_output:
        return payload

    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return payload

    for excl_layer in excluded_non_empty_layers:
        cand_excl = _filter_authority_candidates(chunks, excl_layer, kind_filter, type_filter)
        if not cand_excl:
            continue
        scored_excl, b_excl, d_excl = score_candidates(
            chunks, emb, q, cand_excl, embdr, profile,
            qv=qv, bm25_stats=bm25_stats, return_raw_signals=True,
        )
        n_eligible = 0
        for idx_e, _ in scored_excl:
            d_val_e = d_excl.get(idx_e, -1.0) if is_hybrid else None
            b_val_e = b_excl.get(idx_e, 0.0)
            c_e = chunks[idx_e]
            cand_lang_e = c_e.get("lang_bucket") or classify_lang_bucket(c_e["text"])
            ok_e, _, _, _, _ = _evaluate_reserve_gate(
                d_val_e, b_val_e, bg_p50, bg_sample_size, is_hybrid, profile,
                cand_lang=cand_lang_e,
                bg_p50_lang=bg_p50_by_lang.get(cand_lang_e),
                bg_sample_lang=bg_sample_by_lang.get(cand_lang_e, 0),
                reserve_bg_scope=eff_bg_scope,
                reserve_bg_lang_shortage=eff_bg_shortage,
                reserve_cross_lang_floor_dense=eff_cross_floor,
                is_cross_lingual=(query_bucket != cand_lang_e),
            )
            if ok_e:
                n_eligible += 1
        if n_eligible > 0:
            print(
                f"[hint] {n_eligible} candidate(s) in excluded layer '{excl_layer}' "
                f"— re-run with --include-authority {excl_layer}",
                file=sys.stderr,
            )

    print(f"index: updated {meta['updated']} | {meta['chunks']} chunks / "
          f"{meta['files']} files | model {meta['model']} | search_mode: {search_mode}")
    if search_mode == "bm25_only":
        print("WARNING: search_mode: bm25_only (dense embeddings disabled)")
    print(f"query: {q}\n")

    for r in payload_results:
        auth = r["authority"]
        prefix = "[ARCHIVED] " if auth == "archived" else ("[DERIVED] " if auth == "derived" else "")
        text = r["text"] if len(r["text"]) <= 400 else r["text"][:400] + "…"
        mark = f" (expanded via link from {r['expanded_via']})" if r["expanded_via"] else ""
        print(f"{r['rank']}. [{r['score']:.4f}] {prefix}[{r['kind']}/{auth}] {r['file']}:{r['line']}{mark}\n{text}\n")
    return payload


def _diagnose_lang_coverage(
    chunks: List[Dict[str, Any]],
    min_chunks: int = 10,
) -> Tuple[List[str], List[str]]:
    """Return (bg_lang_shortage_warns, calibration_hints) for reserve vs Path A buckets."""
    path_a_counts: Counter[str] = Counter()
    reserve_counts: Dict[str, Counter[str]] = {}
    for c in chunks:
        kind = c.get("kind") or c.get("type", "memory")
        auth = c.get("authority", "canonical")
        bkt = c.get("lang_bucket") or classify_lang_bucket(c.get("text", ""))
        if auth in DEFAULT_AUTHORITIES:
            if kind != "queue":
                path_a_counts[bkt] += 1
        else:
            reserve_counts.setdefault(auth, Counter())[bkt] += 1

    path_a_nonzero = {b for b, cnt in path_a_counts.items() if cnt > 0}
    warns: List[str] = []
    hints: List[str] = []
    for auth in sorted(reserve_counts):
        for bkt in ("cjk", "latin"):
            n_res = reserve_counts[auth].get(bkt, 0)
            if n_res <= 0:
                continue
            m_path_a = path_a_counts.get(bkt, 0)
            if m_path_a < min_chunks:
                warns.append(
                    f"authority={auth} has {n_res} '{bkt}' chunks, "
                    f"but Path A has only {m_path_a} (<{min_chunks}). "
                    f"Language-matched background will fall back to all-language trimmed mean; "
                    f"consider reserve_bg_lang_shortage=\"high_floor_only\"."
                )
            if any(pb != bkt for pb in path_a_nonzero) or m_path_a == 0:
                hints.append(
                    f"authority={auth} contains '{bkt}' chunks differing from Path A buckets "
                    f"{sorted(path_a_nonzero)}; run `search --explain` on positive and out-of-domain "
                    f"negative queries to calibrate reserve_cross_lang_floor_dense."
                )
    return warns, hints


def cmd_doctor(
    model_dir: Path,
    profile: ModelProfile,
    mode: str = "hybrid",
    no_embed: bool = False,
    stub_embed: bool = False,
    json_output: bool = False,
    target_idx_dir: Optional[Path] = None,
) -> int:
    """Self-diagnosis against an isolated synthetic fixture in a temporary directory."""
    eff_mode = "bm25" if no_embed else mode
    checks: List[Dict[str, Any]] = []
    doc_profile = (
        replace(
            profile,
            profile_id=f"{profile.profile_id}-stub",
            backend="stub",
            dim=8,
            onnx_files=ModelProfile.onnx_files,
        )
        if stub_embed
        else profile
    )

    def record(name: str, passed: bool, detail: str, skipped: bool = False, warn: bool = False) -> None:
        checks.append({"name": name, "passed": passed, "skipped": skipped, "warn": warn, "detail": detail})

    # Resolve effective gate mode and settings (target index_meta overrides profile if present)
    target_idx_meta: Dict[str, Any] = {}
    if target_idx_dir is not None and (target_idx_dir / "index_meta.json").is_file():
        try:
            target_idx_meta = json.loads((target_idx_dir / "index_meta.json").read_text(encoding="utf-8"))
        except Exception:
            target_idx_meta = {}

    eff_gate = target_idx_meta.get("reserve_gate") or profile.reserve_gate or DEFAULT_RESERVE_GATE
    eff_cross_floor = (
        target_idx_meta.get("reserve_cross_lang_floor_dense")
        if target_idx_meta.get("reserve_cross_lang_floor_dense") is not None
        else profile.reserve_cross_lang_floor_dense
    )
    eff_ce_model_path = target_idx_meta.get("reserve_ce_model_path") or profile.reserve_ce_model_path
    eff_ce_threshold = (
        target_idx_meta["reserve_ce_threshold_logit"]
        if target_idx_meta.get("reserve_ce_threshold_logit") is not None
        else profile.reserve_ce_threshold_logit
    )
    eff_ce_max_per_layer = (
        target_idx_meta["reserve_ce_max_candidates_per_layer"]
        if target_idx_meta.get("reserve_ce_max_candidates_per_layer") is not None
        else profile.reserve_ce_max_candidates_per_layer
    )
    eff_ce_max_total = (
        target_idx_meta["reserve_ce_max_candidates_total"]
        if target_idx_meta.get("reserve_ce_max_candidates_total") is not None
        else profile.reserve_ce_max_candidates_total
    )
    eff_min_net_body = (
        target_idx_meta["reserve_min_net_body_chars"]
        if target_idx_meta.get("reserve_min_net_body_chars") is not None
        else profile.reserve_min_net_body_chars
    )

    mg_active, mg_reasons = _check_migration_guard(profile, eff_cross_floor)
    record(
        "reserve_gate_mode",
        True,
        f"configured={eff_gate}, migration_guard={'ACTIVE' if (eff_gate == 'cross_encoder' and mg_active) else 'inactive'}"
        + (f" ({'; '.join(mg_reasons)})" if mg_reasons else ""),
        warn=bool(eff_gate == "cross_encoder" and mg_active),
    )

    if eff_gate == "dense":
        record(
            "ce_recommendation",
            True,
            "INFO: reserve_gate='cross_encoder' is available for OR-rescue gating "
            "(set reserve_gate='cross_encoder' and reserve_ce_model_path).",
        )
        if profile.reserve_bg_margin <= 0.0:
            record(
                "low_margin_warning",
                True,
                f"WARN: reserve_bg_margin={profile.reserve_bg_margin} <= 0.0 (margin gate disabled/non-positive).",
                warn=True,
            )
        elif profile.reserve_bg_margin < 0.015:
            record(
                "low_margin_warning",
                True,
                f"WARN: reserve_bg_margin={profile.reserve_bg_margin} < 0.015 (high false-positive risk).",
                warn=True,
            )
        if (
            profile.reserve_bg_margin < 0.015
            and eff_cross_floor is not None
            and profile.floor_dense < eff_cross_floor
        ):
            record(
                "pass1_asymmetry_warning",
                True,
                f"WARN: reserve_bg_margin={profile.reserve_bg_margin} < 0.015 with "
                f"floor_dense={profile.floor_dense} < reserve_cross_lang_floor_dense={eff_cross_floor} "
                f"(Pass 1 lexical asymmetry).",
                warn=True,
            )
    else:
        # cross_encoder mode checks: onnxruntime, model/tokenizer existence & size, sanity, smoke test
        ort_ok = False
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer  # noqa: F401
            ort_ok = True
            record("ce_onnxruntime", True, f"onnxruntime={ort.__version__}")
        except Exception as e:
            record("ce_onnxruntime", False, f"onnxruntime/tokenizers import failed: {e}")

        ce_files_ok = False
        try:
            onnx_p, tok_p = validate_ce_model_dir(eff_ce_model_path)
            onnx_mb = onnx_p.stat().st_size / (1024 * 1024)
            tok_mb = tok_p.stat().st_size / (1024 * 1024)
            ce_files_ok = True
            record(
                "ce_model_files",
                True,
                f"onnx={onnx_p} ({onnx_mb:.1f} MiB), tokenizer={tok_p} ({tok_mb:.2f} MiB)",
            )
        except Exception as e:
            record("ce_model_files", False, str(e))

        sanity_issues: List[str] = []
        if eff_ce_max_per_layer <= 0:
            sanity_issues.append(f"reserve_ce_max_candidates_per_layer={eff_ce_max_per_layer} <= 0")
        if eff_ce_max_total < eff_ce_max_per_layer:
            sanity_issues.append(
                f"reserve_ce_max_candidates_total={eff_ce_max_total} < per_layer={eff_ce_max_per_layer}"
            )
        if eff_min_net_body < 0:
            sanity_issues.append(f"reserve_min_net_body_chars={eff_min_net_body} < 0")
        if not math.isfinite(float(eff_ce_threshold)):
            sanity_issues.append(f"reserve_ce_threshold_logit={eff_ce_threshold} not finite")
        record(
            "ce_config_sanity",
            len(sanity_issues) == 0,
            "ok" if not sanity_issues else "; ".join(sanity_issues),
        )

        if ort_ok and ce_files_ok:
            try:
                ce_smoke_reranker = CrossEncoderReranker(eff_ce_model_path or "")
                smoke_q = "プロジェクトの現在の摩擦はなに"
                smoke_pos = (
                    "現在の摩擦は、設計チームと営業チームの納期認識のずれである。"
                    "週次会議で認識をすり合わせる場を設け、対立点を一覧化して解消を進めている。"
                )
                smoke_neg = (
                    "摩擦係数の測定記録: 静止摩擦係数は材質の組み合わせで決まる。"
                    "潤滑剤を塗布すると動摩擦係数は大きく低下する。今回の測定では鋼と真鍮の組み合わせで0.32を記録した。"
                )
                smoke_logits, smoke_infer_ms = ce_smoke_reranker.score_pairs(
                    smoke_q, [smoke_pos, smoke_neg]
                )
                pos_logit, neg_logit = smoke_logits[0], smoke_logits[1]
                smoke_ok = (pos_logit >= 0.5) and (neg_logit < 0.0)
                record(
                    "ce_smoke_test",
                    smoke_ok,
                    f"pos_logit={pos_logit:.4f} (>=0.5), neg_logit={neg_logit:.4f} (<0.0), "
                    f"load_ms={ce_smoke_reranker.load_ms:.1f}, infer_ms={smoke_infer_ms:.1f}",
                )
            except Exception as e:
                record("ce_smoke_test", False, f"CE smoke test failed: {e}")
        else:
            record("ce_smoke_test", False, "skipped due to missing onnxruntime or CE model files")

    # 1. Model verification
    if eff_mode == "bm25":
        record("model_check", True, "skipped in bm25_only mode", skipped=True)
    else:
        try:
            embdr = init_embedder(model_dir, doc_profile, eff_mode, stub_embed=stub_embed)
            import numpy as np
            vec = embdr.embed([doc_profile.query_prefix + "doctor probe"])
            norm = float(np.linalg.norm(vec[0])) if vec.shape == (1, doc_profile.dim) else 0.0
            ok = vec.shape == (1, doc_profile.dim) and norm > 0.0
            tag = "stub" if stub_embed else "onnx"
            record("model_check", ok, f"backend={tag}, dim={vec.shape[1]}, norm={norm:.4f}")
        except Exception as e:
            record("model_check", False, str(e))
            _print_doctor_report(checks, json_output)
            return 1

    # 2-4. Synthetic fixture in isolated temp directory (never touches production)
    with tempfile.TemporaryDirectory(prefix="memory_search_doctor_") as tmp:
        tmp_path = Path(tmp)
        root_dir = tmp_path / "corpus"
        idx_dir = tmp_path / "index"
        (root_dir / "goals" / "legacy").mkdir(parents=True)
        (root_dir / "derived").mkdir(parents=True)
        (root_dir / "backup-20250101").mkdir(parents=True)
        (root_dir / "memory").mkdir(parents=True)

        (root_dir / "MEMORY.md").write_text(
            "# Core Protocol\n\n"
            "Alpha-Protocol-2026: 東京データセンターのフェイルオーバー手順は snapshot-gate を使う。\n",
            encoding="utf-8",
        )
        for day in range(1, 21):
            (root_dir / "memory" / f"2026-01-{day:02d}.md").write_text(
                f"## 2026-01-{day:02d} 定時配信\n"
                "Alpha-Protocol-2026: 東京データセンターのフェイルオーバー手順は snapshot-gate を使う。\n",
                encoding="utf-8",
            )
        (root_dir / "goals" / "legacy" / "GOAL.md").write_text(
            "# Legacy Goal\n\n"
            "- status: closed\n"
            "Legacy-Archive-Goal: 旧バックアップ計画 2024 のアーカイブ済み仕様。\n",
            encoding="utf-8",
        )
        (root_dir / "backup-20250101" / "snapshot.md").write_text(
            "# Snapshot Note\n\n"
            "Dated-Backup-Snapshot: 2025年1月1日のアーカイブスナップショット。\n",
            encoding="utf-8",
        )
        (root_dir / "derived" / "summary.md").write_text(
            "# Derived Summary\n\n"
            "Derived-Summary-Note: 四半期レビューから抽出した派生サマリー。\n",
            encoding="utf-8",
        )
        (root_dir / "candidates.md").write_text(
            "# Candidates\n\n"
            "- Ephemeral-Draft-Item: 未検証の下書きメモ。\n",
            encoding="utf-8",
        )
        corpus_cfg = tmp_path / "corpus.json"
        corpus_cfg.write_text(
            json.dumps({
                "sources": [
                    {"id": "index", "kind": "memory", "authority": "canonical", "paths": ["MEMORY.md"], "chunker": "heading"},
                    {"id": "journal", "kind": "journal", "authority": "ephemeral", "paths": ["memory/*.md"], "chunker": "heading"},
                    {"id": "goals", "kind": "goal", "authority": "canonical", "paths": ["goals/*/GOAL.md"], "chunker": "heading"},
                    {"id": "backups", "kind": "journal", "authority": "canonical", "paths": ["backup-*/*.md"], "chunker": "heading"},
                    {"id": "derived", "kind": "derived", "authority": "derived", "paths": ["derived/*.md"], "chunker": "heading"},
                    {"id": "queue", "kind": "queue", "authority": "ephemeral", "paths": ["candidates.md"], "chunker": "record"},
                ],
                "authority_resolvers": [
                    {"type": "corpus_explicit", "path": "derived/**", "authority": "derived"},
                    {"type": "path_date_folder", "regex": r"(^|/)backup-\d{8}/", "authority": "archived"},
                    {"type": "item_status", "field": "status", "map": {"closed": "archived", "active": "canonical"}},
                ],
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Build fixture index
        cmd_update(
            root=root_dir, corpus_cfg=corpus_cfg, idx_dir=idx_dir, model_dir=model_dir,
            inventory_path=None, no_embed=no_embed, mode=eff_mode, profile=doc_profile, stub_embed=stub_embed,
            print_output=False,
        )
        idx_meta = json.loads((idx_dir / "index_meta.json").read_text(encoding="utf-8"))
        counts = idx_meta.get("corpus_stats", {}).get("authority_counts", {})
        build_ok = all(counts.get(k, 0) > 0 for k in ("canonical", "archived", "derived", "ephemeral"))
        record("fixture_build", build_ok, f"authority_counts={counts}")

        # D11: layer_counts accounting invariant: raw - collapsed.by_source_layer == indexed
        lc = idx_meta.get("layer_counts") or {}
        lc_raw = lc.get("raw") or {}
        lc_idx = lc.get("indexed") or {}
        lc_col_total = (lc.get("collapsed") or {}).get("total")
        lc_col_by_layer = (lc.get("collapsed") or {}).get("by_source_layer") or {}
        lc_layers = set(lc_raw) | set(lc_idx) | set(lc_col_by_layer)
        lc_ok = (
            bool(lc_raw)
            and bool(lc_idx)
            and isinstance(lc_col_total, int)
            and lc_col_total == sum(lc_col_by_layer.get(k, 0) for k in lc_layers)
            and all(
                lc_raw.get(k, 0) - lc_col_by_layer.get(k, 0) == lc_idx.get(k, 0)
                for k in lc_layers
            )
        )
        record(
            "layer_counts_invariant",
            lc_ok,
            f"raw={lc_raw}, collapsed={lc_col_by_layer}, indexed={lc_idx}",
        )

        # Basic search: canonical top-1
        res_basic = cmd_search(
            idx_dir, model_dir, None, "Alpha-Protocol-2026 snapshot-gate", 5,
            no_embed=no_embed, mode=eff_mode, profile=doc_profile, json_output=True, stub_embed=stub_embed, print_output=False,
        )
        top1 = res_basic["results"][0] if res_basic["results"] else None
        basic_ok = bool(top1 and top1["file"] == "MEMORY.md" and top1["authority"] == "canonical")
        record("basic_search_top1", basic_ok, f"top1={top1['file'] if top1 else None} ({top1['authority'] if top1 else None})")

        # Default search leak check
        leaked = [r for r in res_basic["results"] if r["authority"] in ("archived", "derived")]
        record("default_no_leak", len(leaked) == 0, f"leaked={len(leaked)}")

        # Verbatim echo dedup check (20 ephemeral copies -> canonical remains representative & top-1)
        collapsed = int(idx_meta.get("corpus_stats", {}).get("dedup_collapsed_chunks", 0))
        top1_dup = int(top1.get("duplicate_count", 0)) if top1 else 0
        dedup_ok = bool(basic_ok and collapsed >= 20 and top1_dup >= 20)
        record("verbatim_echo_dedup", dedup_ok, f"collapsed={collapsed}, top1_dup_count={top1_dup}, top1_auth={top1['authority'] if top1 else None}")

        # --include-authority archived (Path B independent search path)
        res_arch = cmd_search(
            idx_dir, model_dir, None, "Legacy-Archive-Goal アーカイブ", 5,
            include_authority=["archived"],
            no_embed=no_embed, mode=eff_mode, profile=doc_profile, json_output=True, stub_embed=stub_embed, print_output=False,
        )
        arch_hits = [r for r in res_arch["results"] if r["authority"] == "archived"]
        arch_via_ok = any(r.get("matched_via") == "authority_reserve" for r in arch_hits)
        record("include_authority_archived", len(arch_hits) > 0 and arch_via_ok, f"archived_hits={len(arch_hits)}")

        # --include-authority derived (Path B independent search path)
        res_der = cmd_search(
            idx_dir, model_dir, None, "Derived-Summary-Note 派生サマリー", 5,
            include_authority=["derived"],
            no_embed=no_embed, mode=eff_mode, profile=doc_profile, json_output=True, stub_embed=stub_embed, print_output=False,
        )
        der_hits = [r for r in res_der["results"] if r["authority"] == "derived"]
        der_via_ok = any(r.get("matched_via") == "authority_reserve" for r in der_hits)
        record("include_authority_derived", len(der_hits) > 0 and der_via_ok, f"derived_hits={len(der_hits)}")
        record("independent_search_path", arch_via_ok and der_via_ok, f"archived_via_reserve={arch_via_ok}, derived_via_reserve={der_via_ok}")

        # 0-count authority warning check
        res_warn = cmd_search(
            idx_dir, model_dir, None, "Alpha-Protocol-2026", 5,
            include_authority=["nonexistent_auth"],
            no_embed=no_embed, mode=eff_mode, profile=doc_profile, json_output=True, stub_embed=stub_embed, print_output=False,
        )
        warn_ok = any("has 0 chunks in index" in w for w in res_warn["warnings"])
        record("zero_authority_warning", warn_ok, f"warnings={len(res_warn['warnings'])}")

    # 5. Optional target index language-coverage, calibration & heading-only check (D16, D18, v5)
    if target_idx_dir is not None and (target_idx_dir / "chunks.json").is_file():
        target_chunks = json.loads((target_idx_dir / "chunks.json").read_text(encoding="utf-8"))
        heading_only_cnt = sum(1 for c in target_chunks if _is_heading_only_chunk(c.get("text", "")))
        if heading_only_cnt > 0:
            record(
                "heading_only_chunks",
                True,
                f"WARN: {heading_only_cnt} heading-only chunk(s) remain in index '{target_idx_dir}'; "
                f"run `update` to rebuild with chunker_version={CHUNKER_VERSION}.",
                warn=True,
            )
        else:
            record("heading_only_chunks", True, "0 heading-only chunks in target index")
        shortage_warns, cal_hints = _diagnose_lang_coverage(
            target_chunks, min_chunks=doc_profile.reserve_bg_min_chunks
        )
        for msg in shortage_warns:
            record("bg_lang_shortage", True, msg, warn=True)
        for msg in cal_hints:
            record("calibration_hint", True, msg, warn=True)

    _print_doctor_report(checks, json_output)
    return 0 if all(c["passed"] for c in checks) else 1


def _print_doctor_report(checks: List[Dict[str, Any]], json_output: bool) -> None:
    all_passed = all(c["passed"] for c in checks)
    if json_output:
        print(json.dumps({
            "passed": all_passed,
            "warnings": [c["detail"] for c in checks if c.get("warn")],
            "checks": checks,
        }, ensure_ascii=False, indent=2))
        return
    print("=== memory_search doctor (Phase 1 + Phase 2) ===")
    for c in checks:
        if c.get("warn"):
            tag = "warn"
        elif c.get("skipped"):
            tag = "SKIP"
        else:
            tag = "PASS" if c["passed"] else "FAIL"
        print(f"[{tag}] {c['name']}: {c['detail']}")
    print(f"Doctor summary: {'PASS' if all_passed else 'FAIL'}")


def main(argv: Optional[List[str]] = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help="メモリルートディレクトリ")
    common.add_argument("--corpus", default=argparse.SUPPRESS, help="corpus.json のパス")
    common.add_argument("--index-dir", default=argparse.SUPPRESS, help="インデックス保存先ディレクトリ")
    common.add_argument("--model-dir", default=argparse.SUPPRESS, help="ローカル埋め込みモデルディレクトリ")
    common.add_argument("--inventory", default=argparse.SUPPRESS, help="アーカイブ判定用の goal_inventory.md")
    common.add_argument("--canonical-map", default=argparse.SUPPRESS, help="リンク展開用の canonical-map.md")
    common.add_argument("--no-embed", action="store_true", default=argparse.SUPPRESS, help="BM25 のみで動作（--mode bm25 のエイリアス）")
    common.add_argument("--mode", choices=["hybrid", "bm25"], default=argparse.SUPPRESS, help="検索/構築モード (hybrid | bm25)")
    common.add_argument("--profile", default=argparse.SUPPRESS, help="ModelProfile プリセットID または JSON ファイルパス")

    ap = argparse.ArgumentParser(
        description="kind x authority 構造化メモリ検索 (BM25 / ハイブリッド) — 「本体が正」原則: canonical > ephemeral 乗算重み、非デフォルト authority は独立パス+フロアで検索"
    )
    ap.add_argument("--root", default=os.environ.get("MEMORY_SEARCH_ROOT", "."), help="メモリルートディレクトリ")
    ap.add_argument("--corpus", default=os.environ.get("MEMORY_SEARCH_CORPUS", str(BASE / "templates/corpus.json")), help="corpus.json のパス")
    ap.add_argument("--index-dir", default=os.environ.get("MEMORY_SEARCH_INDEX_DIR", str(BASE / "index")), help="インデックス保存先ディレクトリ")
    ap.add_argument("--model-dir", default=os.environ.get("MEMORY_SEARCH_MODEL_DIR", str(BASE / "model")), help="ローカル埋め込みモデルディレクトリ")
    ap.add_argument("--inventory", default=os.environ.get("MEMORY_SEARCH_INVENTORY"), help="アーカイブ判定用の goal_inventory.md")
    ap.add_argument("--canonical-map", default=os.environ.get("MEMORY_SEARCH_CANONICAL_MAP"), help="リンク展開用の canonical-map.md")
    ap.add_argument("--no-embed", action="store_true", help="BM25 のみで動作（--mode bm25 のエイリアス）")
    ap.add_argument("--mode", choices=["hybrid", "bm25"], default=os.environ.get("MEMORY_SEARCH_MODE", "hybrid"), help="検索/構築モード (hybrid | bm25)")
    ap.add_argument("--profile", default=os.environ.get("MEMORY_SEARCH_PROFILE", DEFAULT_PROFILE_ID), help="ModelProfile プリセットID または JSON ファイルパス")

    sub = ap.add_subparsers(dest="command", required=True)
    up = sub.add_parser("update", parents=[common], help="コーパスを索引化・差分更新")
    up.add_argument("--file", default=None, help="単一ファイルのみ差分更新")
    up.add_argument("--dedup", choices=["normalized", "exact", "off"], default=None, help="索引時の重複畳み込み方式 (デフォルト: normalized)")

    sp = sub.add_parser("search", parents=[common], help="インデックスを検索")
    sp.add_argument("query", help="検索クエリ")
    sp.add_argument("--top", type=int, default=5, help="取得件数")
    sp.add_argument("--type", choices=["index", "archive", "goal"], default=None)
    sp.add_argument("--kind", default=None)
    sp.add_argument("--include-authority", action="append", default=None, help="検索に含める非デフォルト authority（カンマ区切り・複数指定可）")
    sp.add_argument("--include-archived", action="store_true", help="--include-authority archived のエイリアス")
    sp.add_argument("--include-derived", action="store_true", help="--include-authority derived のエイリアス")
    sp.add_argument("--expand", action="store_true")
    sp.add_argument("--json", action="store_true", help="JSON 形式で結果を出力")
    sp.add_argument("--explain", action="store_true", help="予約枠ゲートの候補別スコアと判定理由を JSON 出力に含める")

    dp = sub.add_parser("doctor", parents=[common], help="合成フィクスチャを用いた自己診断")
    dp.add_argument("--stub-embed", action="store_true", help="ONNX モデル不在時に8次元スタブ埋め込みでコードパスを検証")
    dp.add_argument("--json", action="store_true", help="JSON 形式で診断結果を出力")

    if argv is None and len(sys.argv) == 1:
        ap.print_help()
        return 0
    a = ap.parse_args(argv)

    try:
        profile = load_model_profile(a.profile)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    root = Path(a.root).expanduser()
    corpus_cfg = Path(a.corpus).expanduser()
    idx_dir = Path(a.index_dir).expanduser()
    model_dir = Path(a.model_dir).expanduser()
    inventory_path = Path(a.inventory).expanduser() if getattr(a, "inventory", None) else (root / "goal_inventory.md")
    map_path = Path(a.canonical_map).expanduser() if getattr(a, "canonical_map", None) else (root / "canonical-map.md")
    no_embed = bool(getattr(a, "no_embed", False))
    mode = getattr(a, "mode", "hybrid")

    try:
        if a.command == "update":
            cmd_update(root, corpus_cfg, idx_dir, model_dir, inventory_path, a.file,
                       no_embed=no_embed, mode=mode, profile=profile, dedup_mode=a.dedup)
        elif a.command == "search":
            cmd_search(idx_dir, model_dir, map_path, a.query, a.top, a.type, a.kind,
                       a.include_archived, a.include_derived, a.include_authority,
                       a.expand, no_embed=no_embed, mode=mode, profile=profile,
                       json_output=a.json, explain=a.explain)
        elif a.command == "doctor":
            return cmd_doctor(model_dir, profile, mode=mode, no_embed=no_embed,
                              stub_embed=a.stub_embed, json_output=a.json, target_idx_dir=idx_dir)
    except ModelLoadError as e:
        print(str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
