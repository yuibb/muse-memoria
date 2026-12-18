#!/usr/bin/env python3
"""マニフェスト駆動の安全適用ツール (apply_patch.py)

Python標準ライブラリのみで動作する。
TOCTOU防御（SHA-256ベースハッシュゲート）、atomic write + 読み戻し検証、
および保護ファイル向けの二段階ステージ適用を提供する。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import difflib
import fnmatch
import glob
import hashlib
import json
import os
import stat
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFLICT = 2
EXIT_VERIFY_FAIL = 3

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_DIR = os.path.dirname(_BASE_DIR)
DEFAULT_PROTECTED_PATH = os.path.join(_PKG_DIR, "templates", "protected.json")
DEFAULT_STAGING_DIR = os.path.join(_PKG_DIR, "staging")


def resolve_path(raw_path: str) -> str:
    return os.path.realpath(os.path.expanduser(raw_path))


def _check_root(entries: List[Dict[str, Any]], root: Optional[str]) -> int:
    """--root 指定時、全エントリのパスが root 配下にあることを強制する（任意の多層防御）。"""
    if not root:
        return EXIT_OK
    root_real = resolve_path(root)
    for entry in entries:
        rp = resolve_path(str(entry.get("path", "")))
        if os.path.commonpath([rp, root_real]) != root_real:
            print(f"ERROR: path is outside --root ({root_real}): {rp}", file=sys.stderr)
            return EXIT_CONFLICT
    return EXIT_OK


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def apply_replacements(text: str, replacements: List[Dict[str, str]]) -> str:
    cur = text
    for i, rep in enumerate(replacements):
        old = rep["old"]
        new = rep["new"]
        cnt = cur.count(old)
        if cnt != 1:
            raise ValueError(f"replacement[{i}] の old が {cnt} 回出現しました（1回のみ許可）")
        cur = cur.replace(old, new, 1)
    return cur


def load_protected_globs(protected_path: str) -> List[str]:
    if not os.path.isfile(protected_path):
        return []
    with open(protected_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    globs = list(data.get("protected_globs", []))
    for g in globs:
        if "<" in g:
            print(
                f"WARNING: protected_globs にプレースホルダが残っています: {g} "
                "（protected.json を実パスに書き換えるまで、このパターンは保護として機能しません）",
                file=sys.stderr,
            )
    return globs


def _split_path_parts(path: str) -> List[str]:
    """正規化済みパスをルート＋各セグメントのリストに分解する。"""
    norm = os.path.normpath(path)
    parts: List[str] = []
    while True:
        head, tail = os.path.split(norm)
        if tail:
            parts.append(tail)
            norm = head
        else:
            if head:
                parts.append(head)
            break
    parts.reverse()
    return parts


def _match_parts(path_parts: List[str], pat_parts: List[str]) -> bool:
    """パスセグメント列同士を glob 規則で照合する（`**` は 0 階層以上に一致、単一 `*` は階層を跨がない）。"""
    m, n = len(path_parts), len(pat_parts)
    memo: Dict[Tuple[int, int], bool] = {}

    def dp(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if j == n:
            res = i == m
        elif pat_parts[j] == "**":
            res = dp(i, j + 1) or (i < m and dp(i + 1, j))
        elif i < m and fnmatch.fnmatch(path_parts[i], pat_parts[j]):
            res = dp(i + 1, j + 1)
        else:
            res = False
        memo[key] = res
        return res

    return dp(0, 0)


def match_protected_glob(raw_path: str, pat: str) -> bool:
    """パスが保護グロブに一致するかを判定する（警告側と保護判定側の単一正本）。

    `**` は 0 階層以上のディレクトリにマッチし、単一 `*` はディレクトリ区切りを跨がない。
    シンボリックリンク経由（abs）および実パス経由（real）の双方で照合する。
    """
    abs_target = os.path.abspath(os.path.expanduser(raw_path))
    real_target = os.path.realpath(abs_target)
    abs_pat = os.path.abspath(os.path.expanduser(pat))
    real_pat = os.path.realpath(abs_pat)
    return (
        _match_parts(_split_path_parts(abs_target), _split_path_parts(abs_pat))
        or _match_parts(_split_path_parts(real_target), _split_path_parts(real_pat))
    )


def warn_if_protected_matches_nothing(protected_path: str) -> None:
    """保護グロブが実在ファイルに1件もマッチしない場合に警告する。

    雛形の初期値（~/AGENTS.md 等）はメモリ本体がホーム直下でない配置では
    何にも当たらず、「警告が出ない＝保護が効いている」という誤認を生む。
    その状態を黙って通さないための安全網（適用自体は止めない）。
    """
    globs = load_protected_globs(protected_path)
    if not globs:
        print(
            "WARNING: protected_globs が空です（保護対象が1件も登録されていません）",
            file=sys.stderr,
        )
        return
    for pat in globs:
        if "<" in pat:
            continue  # プレースホルダは load_protected_globs 側で警告済み
        for cand in glob.glob(os.path.expanduser(pat), recursive=True):
            if os.path.isfile(cand) and match_protected_glob(cand, pat):
                return
    print(
        "WARNING: protected_globs が実在ファイルに1件もマッチしません: "
        + ", ".join(globs)
        + "（protected.json を自分のメモリ配置に合わせて書き換えるまで、保護は効いていません）",
        file=sys.stderr,
    )


def classify_path(raw_path: str, protected_path: str = DEFAULT_PROTECTED_PATH) -> Tuple[bool, str]:
    abs_target = os.path.abspath(os.path.expanduser(raw_path))
    real_target = os.path.realpath(abs_target)
    for pat in load_protected_globs(protected_path):
        if match_protected_glob(raw_path, pat):
            return True, f"保護グロブ一致 ({pat})"

    if os.path.exists(real_target):
        mode = os.stat(real_target).st_mode
        parent = os.path.dirname(real_target) or "."
        writable = os.access(real_target, os.W_OK) and bool(mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        if not writable or not os.access(parent, os.W_OK):
            return True, "書き込み不可"
    return False, "通常"


def atomic_write_bytes(path: str, data: bytes) -> None:
    parent = os.path.dirname(path) or "."
    orig_mode = stat.S_IMODE(os.stat(path).st_mode) if os.path.exists(path) else None
    fd, tmp_path = tempfile.mkstemp(prefix=".apply_", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if orig_mode is not None:
            os.chmod(tmp_path, orig_mode)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _load_manifest(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def cmd_prepare(manifest_path: str, root: Optional[str] = None) -> int:
    manifest = _load_manifest(manifest_path)
    entries = manifest.get("entries", [])
    rc = _check_root(entries, root)
    if rc != EXIT_OK:
        return rc
    for entry in entries:
        real_path = resolve_path(entry["path"])
        base_bytes = read_bytes(real_path)
        base_text = base_bytes.decode("utf-8")
        after_text = apply_replacements(base_text, entry["replacements"])
        after_bytes = after_text.encode("utf-8")
        entry["expected_base_sha256"] = sha256_bytes(base_bytes)
        entry["expected_after_sha256"] = sha256_bytes(after_bytes)

    out_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    atomic_write_bytes(resolve_path(manifest_path), out_text.encode("utf-8"))
    print(out_text, end="")
    return EXIT_OK


def write_stage_entry(
    stage_entry_dir: str,
    raw_path: str,
    real_path: str,
    base_text: str,
    after_text: str,
    base_hash: str,
    after_hash: str,
) -> None:
    os.makedirs(stage_entry_dir, exist_ok=True)
    with open(os.path.join(stage_entry_dir, "after.txt"), "w", encoding="utf-8", newline="") as f:
        f.write(after_text)

    diff_lines = difflib.unified_diff(
        base_text.splitlines(keepends=True),
        after_text.splitlines(keepends=True),
        fromfile=f"a/{os.path.basename(real_path)}",
        tofile=f"b/{os.path.basename(real_path)}",
    )
    with open(os.path.join(stage_entry_dir, "change.diff"), "w", encoding="utf-8", newline="") as f:
        f.writelines(diff_lines)

    meta = {
        "raw_path": raw_path,
        "resolved_path": real_path,
        "expected_base_sha256": base_hash,
        "expected_after_sha256": after_hash,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(stage_entry_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _new_stage_root(staging_dir: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root = os.path.join(staging_dir, stamp)
    os.makedirs(root, exist_ok=True)
    return root


def cmd_stage(manifest_path: str, staging_dir: str, root: Optional[str] = None) -> int:
    manifest = _load_manifest(manifest_path)
    entries = manifest.get("entries", [])
    rc = _check_root(entries, root)
    if rc != EXIT_OK:
        return rc
    stage_root = _new_stage_root(staging_dir)
    multi = len(entries) > 1

    for idx, entry in enumerate(entries):
        raw_path = entry["path"]
        real_path = resolve_path(raw_path)
        base_bytes = read_bytes(real_path)
        base_hash = sha256_bytes(base_bytes)
        expected_base = entry.get("expected_base_sha256")
        if expected_base and base_hash != expected_base:
            print(f"CONFLICT: base hash mismatch for {raw_path}", file=sys.stderr)
            return EXIT_CONFLICT

        base_text = base_bytes.decode("utf-8")
        after_text = apply_replacements(base_text, entry["replacements"])
        after_hash = sha256_bytes(after_text.encode("utf-8"))
        sub_dir = os.path.join(stage_root, f"{idx:02d}_{os.path.basename(real_path)}") if multi else stage_root
        write_stage_entry(sub_dir, raw_path, real_path, base_text, after_text, base_hash, after_hash)

    print(stage_root)
    return EXIT_OK


def _preflight_entries(entries: List[Dict[str, Any]]) -> int:
    """適用開始前に全エントリの base ハッシュ一致と old 出現回数(1回)を一括検証する。"""
    for entry in entries:
        raw_path = entry["path"]
        expected_base = entry.get("expected_base_sha256")
        expected_after = entry.get("expected_after_sha256")
        if not expected_base or not expected_after:
            print(f"ERROR: expected hashes missing in manifest for {raw_path} (run --prepare first)", file=sys.stderr)
            return EXIT_ERROR

        real_path = resolve_path(raw_path)
        base_bytes = read_bytes(real_path)
        base_hash = sha256_bytes(base_bytes)
        if base_hash != expected_base:
            print(f"CONFLICT: preflight base hash mismatch for {raw_path}", file=sys.stderr)
            return EXIT_CONFLICT

        base_text = base_bytes.decode("utf-8")
        try:
            after_text = apply_replacements(base_text, entry["replacements"])
        except ValueError as e:
            print(f"CONFLICT: preflight replacement check failed for {raw_path}: {e}", file=sys.stderr)
            return EXIT_CONFLICT

        after_hash = sha256_bytes(after_text.encode("utf-8"))
        if after_hash != expected_after:
            print(f"CONFLICT: preflight computed after hash mismatch for {raw_path}", file=sys.stderr)
            return EXIT_CONFLICT
    return EXIT_OK


def cmd_apply(manifest_path: str, staging_dir: str, protected_path: str, root: Optional[str] = None) -> int:
    manifest = _load_manifest(manifest_path)
    entries = manifest.get("entries", [])
    rc = _check_root(entries, root)
    if rc != EXIT_OK:
        return rc
    preflight_rc = _preflight_entries(entries)
    if preflight_rc != EXIT_OK:
        return preflight_rc
    warn_if_protected_matches_nothing(protected_path)

    stage_root: Optional[str] = None

    for idx, entry in enumerate(entries):
        raw_path = entry["path"]
        expected_base = entry.get("expected_base_sha256")
        expected_after = entry.get("expected_after_sha256")
        if not expected_base or not expected_after:
            print(f"ERROR: expected hashes missing in manifest for {raw_path} (run --prepare first)", file=sys.stderr)
            return EXIT_ERROR

        real_path = resolve_path(raw_path)
        base_bytes = read_bytes(real_path)
        base_hash = sha256_bytes(base_bytes)
        if base_hash != expected_base:
            print(f"CONFLICT: base hash mismatch for {raw_path}", file=sys.stderr)
            return EXIT_CONFLICT

        base_text = base_bytes.decode("utf-8")
        after_text = apply_replacements(base_text, entry["replacements"])
        after_bytes = after_text.encode("utf-8")
        after_hash = sha256_bytes(after_bytes)
        if after_hash != expected_after:
            print(f"CONFLICT: computed after hash mismatch for {raw_path}", file=sys.stderr)
            return EXIT_CONFLICT

        is_prot, reason = classify_path(raw_path, protected_path)
        if is_prot:
            if stage_root is None:
                stage_root = _new_stage_root(staging_dir)
            sub_dir = os.path.join(stage_root, f"{idx:02d}_{os.path.basename(real_path)}") if len(entries) > 1 else stage_root
            write_stage_entry(sub_dir, raw_path, real_path, base_text, after_text, base_hash, after_hash)
            print(f"STAGED ({reason}): {raw_path} -> {sub_dir}")
            continue

        atomic_write_bytes(real_path, after_bytes)
        readback_hash = sha256_bytes(read_bytes(real_path))
        if readback_hash != expected_after:
            print(f"VERIFY_FAIL: readback hash mismatch for {raw_path}", file=sys.stderr)
            return EXIT_VERIFY_FAIL
        print(f"APPLIED: {raw_path}")

    return EXIT_OK


def _verify_one(meta_path: str) -> bool:
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    target = meta["resolved_path"]
    expected = meta["expected_after_sha256"]
    actual = sha256_bytes(read_bytes(target))
    ok = actual == expected
    status = "OK" if ok else "MISMATCH"
    print(f"{status}: {meta['raw_path']} (expected={expected[:12]}, actual={actual[:12]})")
    return ok


def cmd_verify(stage_dir: str) -> int:
    direct_meta = os.path.join(stage_dir, "meta.json")
    if os.path.isfile(direct_meta):
        return EXIT_OK if _verify_one(direct_meta) else EXIT_VERIFY_FAIL

    metas = []
    if os.path.isdir(stage_dir):
        for name in sorted(os.listdir(stage_dir)):
            cand = os.path.join(stage_dir, name, "meta.json")
            if os.path.isfile(cand):
                metas.append(cand)
    if not metas:
        print(f"ERROR: meta.json not found in {stage_dir}", file=sys.stderr)
        return EXIT_ERROR

    all_ok = all(_verify_one(m) for m in metas)
    return EXIT_OK if all_ok else EXIT_VERIFY_FAIL


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="メモリ本体 安全適用ツール (ハッシュゲート + 二段階ステージ)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", metavar="MANIFEST", help="base/after ハッシュを計算してマニフェストへ記録")
    group.add_argument("--apply", metavar="MANIFEST", help="ハッシュゲート付きでマニフェストを適用")
    group.add_argument("--stage", metavar="MANIFEST", help="全エントリをステージ出力")
    group.add_argument("--verify", metavar="STAGE_DIR", help="ステージ済みファイルの適用後ハッシュを検証")
    group.add_argument("--classify", metavar="PATH", help="パスが protected かと理由を表示")
    parser.add_argument("--protected", default=DEFAULT_PROTECTED_PATH, help="protected.json のパス")
    parser.add_argument("--staging-dir", default=DEFAULT_STAGING_DIR, help="ステージ出力先ディレクトリ")
    parser.add_argument("--root", default=None, help="指定した場合、マニフェストの全パスがこのディレクトリ配下であることを強制する（任意の多層防御）")
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return EXIT_OK
    args = parser.parse_args(argv)

    try:
        if args.prepare:
            return cmd_prepare(args.prepare, args.root)
        if args.apply:
            return cmd_apply(args.apply, args.staging_dir, args.protected, args.root)
        if args.stage:
            return cmd_stage(args.stage, args.staging_dir, args.root)
        if args.verify:
            return cmd_verify(args.verify)
        if args.classify:
            warn_if_protected_matches_nothing(args.protected)
            is_prot, reason = classify_path(args.classify, args.protected)
            label = "protected" if is_prot else "normal"
            print(f"{label}: {args.classify} ({reason})")
            return EXIT_OK
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
