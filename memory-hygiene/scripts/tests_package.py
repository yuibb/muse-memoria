#!/usr/bin/env python3
"""パッケージ単体セルフテスト (tests_package.py)

Python標準ライブラリのみで実行可能。一時ディレクトリ内で完結する。
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(os.path.dirname(_HERE))
_SEARCH_SCRIPTS = os.path.join(_PKG_ROOT, "memory-corpus-search", "scripts")
for p in (_HERE, _SEARCH_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import apply_patch
import check_ledger
import check_pending
import quote_gate
import revalidate
import verify_quotes

try:
    import memory_search
except ImportError:
    memory_search = None  # memory-corpus-search 未導入（単体導入）では検索テストをスキップ


class TestPackageSelfTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.staging_dir = os.path.join(self.root, "staging")
        self.protected_json = os.path.join(self.root, "protected.json")
        with open(self.protected_json, "w", encoding="utf-8") as f:
            json.dump({"protected_globs": [os.path.join(self.root, "AGENTS*.md")]}, f)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write(self, rel: str, content: str) -> str:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return path

    def _read(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def test_apply_patch_prepare_apply_and_conflict(self) -> None:
        target = self._write("memo.md", "line1\nold value\nline3\n")
        manifest = self._write("manifest.json", json.dumps({
            "entries": [{"path": target, "replacements": [{"old": "old value", "new": "new value"}]}]
        }))
        self.assertEqual(apply_patch.main(["--prepare", manifest]), apply_patch.EXIT_OK)

        # ハッシュ不一致時は exit 2 (EXIT_CONFLICT) で停止し、ファイルを書き換えない
        self._write("memo.md", "line1\nold value\nexternal edit\n")
        rc_conflict = apply_patch.main([
            "--apply", manifest, "--protected", self.protected_json, "--staging-dir", self.staging_dir
        ])
        self.assertEqual(rc_conflict, apply_patch.EXIT_CONFLICT)

        # 正常フロー: prepare -> apply
        self._write("memo.md", "line1\nold value\nline3\n")
        self.assertEqual(apply_patch.main(["--prepare", manifest]), apply_patch.EXIT_OK)
        rc_ok = apply_patch.main([
            "--apply", manifest, "--protected", self.protected_json, "--staging-dir", self.staging_dir
        ])
        self.assertEqual(rc_ok, apply_patch.EXIT_OK)
        self.assertEqual(self._read(target), "line1\nnew value\nline3\n")

    def test_apply_patch_stages_protected_and_verifies(self) -> None:
        target = self._write("AGENTS_test.md", "rule: A\nrule: B\n")
        manifest = self._write("manifest_prot.json", json.dumps({
            "entries": [{"path": target, "replacements": [{"old": "rule: B", "new": "rule: B2"}]}]
        }))
        self.assertEqual(apply_patch.main(["--prepare", manifest]), apply_patch.EXIT_OK)
        self.assertEqual(apply_patch.main([
            "--apply", manifest, "--protected", self.protected_json, "--staging-dir", self.staging_dir
        ]), apply_patch.EXIT_OK)
        self.assertEqual(self._read(target), "rule: A\nrule: B\n")
        stage_dir = os.path.join(self.staging_dir, os.listdir(self.staging_dir)[0])
        self._write("AGENTS_test.md", self._read(os.path.join(stage_dir, "after.txt")))
        self.assertEqual(apply_patch.main(["--verify", stage_dir]), apply_patch.EXIT_OK)

    def test_check_pending_and_quote_gate(self) -> None:
        self._write("derived/gone.md", "clean\n")
        self._write("derived/zombie.md", "old zombie\n")
        ledger = self._write(
            "open_findings.md",
            "## Pending verification\n"
            "- [Gone] status: pending_verification\n  target: derived/gone.md\n  expect_absent: old zombie\n  expires: 2026-12-15\n"
            "- [Zombie] status: pending_verification\n  target: derived/zombie.md\n  expect_absent: old zombie\n  expires: 2026-12-05\n",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = check_pending.main([ledger, "--today", "2026-12-08", "--json", "--mark"])
        self.assertEqual(rc, 0)
        res = {r["title"]: r["verdict"] for r in json.loads(buf.getvalue())["results"]}
        self.assertEqual(res["Gone"], "verified_gone")
        self.assertEqual(res["Zombie"], "zombie_alert")

        src = self._write("src.md", "2026-12-08 テスト方針を決定した。\n")
        req = self._write("req.json", json.dumps({
            "source_type": "file", "source_path": src, "quote": "2026-12-08 テスト方針を決定した。"
        }))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(quote_gate.main([req]), 0)

    def test_revalidate_and_check_ledger(self) -> None:
        self._write("MEMORY.md", "# 索引\n残存している文言です。\n")
        cands = self._write(
            "candidates.md",
            "## 承認待ち\n"
            "- [ ] (2026-12-01検出) MEMORY.md / 「残存している文言です。」 / 整理 / テスト\n"
            "- [ ] (2026-12-02検出) MEMORY.md / 「消滅した文言 2025-01-01」 / 陳腐化 / テスト\n",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = revalidate.main([cands, "--mode", "all-active", "--home-dir", self.root])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("生存: 1件", out)
        self.assertIn("対象消失の疑い: 1件", out)

        self._write("skills/alpha/SKILL.md", "# alpha\n")
        ledger = self._write("asset-ledger.md", "## カスタムスキル（1件）\n| 名前 | 概要 |\n|---|---|\n| alpha | ok |\n")
        self.assertEqual(check_ledger.check_ledger(ledger, os.path.join(self.root, "skills")), [])

    def test_round2_regressions(self) -> None:
        # (a) revalidate: 複数引用の一部消失は「生存」ではなく「判定保留」
        self._write("MEMORY.md", "# 索引\n残存している文言です。\n")
        cands = self._write(
            "candidates_partial.md",
            "## 承認待ち\n"
            "- [ ] (2026-12-01検出) MEMORY.md / 「残存している文言です。」「消滅した文言」 / 矛盾 / テスト\n",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = revalidate.main([cands, "--mode", "all-active", "--home-dir", self.root])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("生存: 0件", out)
        self.assertIn("判定保留: 1件", out)

        # (b) check_pending: インデント行の status: を --mark が実際に書き換える
        self._write("derived/clean.md", "clean\n")
        ledger = self._write(
            "open_findings_indented.md",
            "## Pending verification\n"
            "- [Indented]\n  status: pending_verification\n  target: derived/clean.md\n  expect_absent: gone phrase\n  expires: 2099-01-01\n",
        )
        with redirect_stdout(io.StringIO()):
            rc = check_pending.main([ledger, "--today", "2026-12-08", "--json", "--mark"])
        self.assertEqual(rc, 0)
        self.assertIn("verified_closed", self._read(ledger))

        # (b2) check_pending: 見出し行の `status :`（コロン前空白）表記ゆれも拾う
        ledger2 = self._write(
            "open_findings_spaced.md",
            "## Pending verification\n"
            "- [Spaced] status : pending_verification\n  target: derived/clean.md\n  expect_absent: gone phrase\n  expires: 2099-01-01\n",
        )
        with redirect_stdout(io.StringIO()):
            rc = check_pending.main([ledger2, "--today", "2026-12-08", "--json", "--mark"])
        self.assertEqual(rc, 0)
        self.assertIn("verified_closed", self._read(ledger2))

        # (c) verify_quotes: 正規化後4文字未満の引用でも T2 が構造的に 0.0 にならない
        body = "zzabczz"
        score, _, _ = verify_quotes._best_local_window("abc", body, list(range(len(body))), body, [0])
        self.assertGreater(score, 0.0)

        # (d) check_ledger: :--- 区切り行の誤認、不在ディレクトリ・不在台帳の ERROR 化
        self._write("skills2/alpha/SKILL.md", "# alpha\n")
        led2 = self._write(
            "asset-ledger2.md",
            "## カスタムスキル（1件）\n| 名前 | 概要 |\n| :--- | :--- |\n| alpha | ok |\n",
        )
        self.assertEqual(check_ledger.check_ledger(led2, os.path.join(self.root, "skills2")), [])
        errs = check_ledger.check_ledger(led2, os.path.join(self.root, "no_such_dir"))
        self.assertTrue(errs and errs[0].startswith("ERROR"))
        errs = check_ledger.check_ledger(os.path.join(self.root, "no_such_ledger.md"), os.path.join(self.root, "skills2"))
        self.assertTrue(errs and errs[0].startswith("ERROR"))

        # (e) apply_patch --root: 範囲外は拒否 (EXIT_CONFLICT=2)、範囲内は通常動作
        inside = self._write("root_in/a.md", "hello\n")
        outside = self._write("outside.md", "hello\n")
        man_out = self._write("man_out.json", json.dumps({"entries": [
            {"path": outside, "replacements": [{"old": "hello", "new": "hi"}]}]}))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = apply_patch.main(["--prepare", man_out, "--root", os.path.join(self.root, "root_in")])
        self.assertEqual(rc, 2)
        man_in = self._write("man_in.json", json.dumps({"entries": [
            {"path": inside, "replacements": [{"old": "hello", "new": "hi"}]}]}))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = apply_patch.main(["--prepare", man_in, "--root", os.path.join(self.root, "root_in")])
        self.assertEqual(rc, 0)

    @unittest.skipIf(memory_search is None, "memory-corpus-search が未導入のため検索テストをスキップ")
    def test_memory_search_bm25_mode(self) -> None:
        self._write("mem/MEMORY.md", "# 索引\nバックアップ手順は apply_patch.py を使う。\n")
        corpus_cfg = self._write("corpus.json", json.dumps([
            {"id": "index", "kind": "memory", "authority": "canonical", "paths": ["MEMORY.md"], "chunker": "heading"}
        ]))
        idx_dir = os.path.join(self.root, "idx")
        with redirect_stdout(io.StringIO()):
            rc_up = memory_search.main([
                "--root", os.path.join(self.root, "mem"), "--corpus", corpus_cfg,
                "--index-dir", idx_dir, "update", "--no-embed"
            ])
        self.assertEqual(rc_up, 0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_s = memory_search.main([
                "--root", os.path.join(self.root, "mem"), "--corpus", corpus_cfg,
                "--index-dir", idx_dir, "search", "バックアップ", "--no-embed"
            ])
        self.assertEqual(rc_s, 0)
        self.assertIn("apply_patch.py", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
