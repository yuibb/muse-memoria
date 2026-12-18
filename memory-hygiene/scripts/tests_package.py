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
import md_comments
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

    def test_html_comment_handling_regressions(self) -> None:
        # 雛形そのまま: 書式例コメントを実エントリとして数えない
        # 単体導入（memory-hygiene/ だけコピー）でも引けるようスクリプト相対で解決する
        templates = os.path.join(_HERE, "..", "templates")
        with open(os.path.join(templates, "candidates.md"), encoding="utf-8") as f:
            sections = revalidate.split_sections(f.read())
        self.assertEqual(revalidate.collect_candidates(sections, "all-active"), [])
        with open(os.path.join(templates, "open_findings.md"), encoding="utf-8") as f:
            self.assertEqual(check_pending.parse_pending_section(f.readlines()), [])

        # revalidate: 見出し末尾コメントで見出しと次行が連結されない／
        # コードスパン内の `<!--` で後続の実候補が巻き込まれない
        md = (
            "## 承認待ち<!-- 運用メモ\n-->\n"
            "- [ ] (2026-12-01検出) MEMORY.md / 「`<!--` の話」 / 整理 / テスト\n"
            "- [ ] (2026-12-02検出) MEMORY.md / 「残存」 / 整理 / テスト <!-- 末尾メモ -->\n"
            "<!-- 書式例\n- [ ] (2026-12-03検出) MEMORY.md / 「例」 / 整理 / 例\n-->\n"
        )
        cands = revalidate.collect_candidates(revalidate.split_sections(md), "all-active")
        self.assertEqual([c.date for c in cands], ["2026-12-01", "2026-12-02"])

        # check_pending: 見出し・実エントリ行の末尾コメント、コードスパン内
        # `<!--`、1行複数コメント＋末尾未閉じ、のいずれでも実エントリを落とさない
        ledger = (
            "## Pending verification <!-- 運用メモ -->\n"
            "- [A] status: pending_verification <!-- 担当メモ -->\n"
            "  target: derived/a.md\n  expect_absent: `<!--` phrase\n  expires: 2099-01-01\n"
            "<!-- a --> <!-- b\n"
            "- [Fake] status: pending_verification\n"
            "  target: derived/fake.md\n  expect_absent: x\n  expires: YYYY-MM-DD\n"
            "-->\n"
            "- [B] status: pending_verification\n"
            "  target: derived/b.md\n  expect_absent: y\n  expires: 2099-01-01\n"
        )
        entries = check_pending.parse_pending_section(ledger.splitlines(keepends=True))
        self.assertEqual([e.title for e in entries], ["A", "B"])
        self.assertEqual(entries[0].fields.get("expires"), "2099-01-01")
        # 行番号保持: B の見出しは元ファイルの行位置と一致する
        self.assertEqual(entries[1].header_line_idx, ledger.splitlines().index(
            "- [B] status: pending_verification"))

        # コードフェンス内のコメント記法は除去しない／改行数は不変
        fenced = "前\n```\n<!-- 例 -->\n```\n<!-- 消える\n複数行 -->\n後\n"
        stripped = md_comments.strip_html_comments(fenced)
        self.assertIn("<!-- 例 -->", stripped)
        self.assertNotIn("消える", stripped)
        self.assertEqual(stripped.count("\n"), fenced.count("\n"))

    def test_protected_zero_match_warning(self) -> None:
        # 実在ファイルに当たらない保護グロブは警告する（保護誤認の防止）
        nowhere = self._write("protected_nowhere.json", json.dumps(
            {"protected_globs": [os.path.join(self.root, "no_such_dir", "AGENTS.md")]}))
        err = io.StringIO()
        with redirect_stderr(err):
            apply_patch.warn_if_protected_matches_nothing(nowhere)
        self.assertIn("1件もマッチしません", err.getvalue())

        # 実在ファイルに当たる場合は警告しない
        self._write("AGENTS.md", "rule\n")
        err = io.StringIO()
        with redirect_stderr(err):
            apply_patch.warn_if_protected_matches_nothing(self.protected_json)
        self.assertEqual(err.getvalue(), "")

        # 雛形のホーム相対初期値はホーム直下の AGENTS.md / MEMORY.md を保護する
        template = os.path.join(_HERE, "..", "templates", "protected.json")
        for name in ("AGENTS.md", "MEMORY.md"):
            is_prot, _ = apply_patch.classify_path(os.path.join("~", name), template)
            self.assertTrue(is_prot, name)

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

        # 領域外クエリ: スコア 0 の結果で埋めず、0 件を返す
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(io.StringIO()):
            rc_s = memory_search.main([
                "--root", os.path.join(self.root, "mem"), "--corpus", corpus_cfg,
                "--index-dir", idx_dir, "search", "zzzz_no_such_term_9999",
                "--no-embed", "--json", "--expand",
            ])
        self.assertEqual(rc_s, 0)
        self.assertEqual(json.loads(buf.getvalue())["results"], [])

        # 単一ヒット: top 件数まで 0 スコアで水増ししない
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(io.StringIO()):
            rc_s = memory_search.main([
                "--root", os.path.join(self.root, "mem"), "--corpus", corpus_cfg,
                "--index-dir", idx_dir, "search", "バックアップ",
                "--no-embed", "--json", "--top", "5",
            ])
        self.assertEqual(rc_s, 0)
        results = json.loads(buf.getvalue())["results"]
        self.assertTrue(results)
        self.assertTrue(all(r["score"] > 0 for r in results))

    def test_round3_md_comments_backticks_and_fences(self) -> None:
        # 再現1: 閉じないバッククォートがある行で後続コメントが除去される
        md1 = (
            "## 承認待ち\n"
            "バッククォート ` を含むメモ <!-- 書式例\n"
            "- [ ] (2026-12-01検出) MEMORY.md / 「書式例」 / 整理 / 例\n"
            "-->\n"
            "- [ ] (2026-12-02検出) MEMORY.md / 「本物」 / 整理 / 実\n"
        )
        stripped1 = md_comments.strip_html_comments(md1)
        self.assertEqual(stripped1.count("\n"), md1.count("\n"))
        cands1 = revalidate.collect_candidates(revalidate.split_sections(md1), "all-active")
        self.assertEqual([c.date for c in cands1], ["2026-12-02"])

        # 同族1a: 閉じない複数バッククォート・不等長バッククォート列の誤閉鎖防止
        md1_edge = (
            "未閉じ `` の後ろ <!-- 消える1 --> 残り1\n"
            "不等長 `foo `` bar <!-- 消える2 --> 残り2\n"
            "内包 `` `<!-- 残る -->` `` <!-- 消える3 -->\n"
            "エスケープ \\` <!-- 消える4 --> \\`\n"
            "二重BS \\\\`<!-- 残る2 -->` <!-- 消える5 -->\n"
            "コード内BS `\\` <!-- 消える6 -->\n"
            "空コメント <!--> と <!---> の後ろ\n"
            "<!-- 複数行\n--> `未閉じ <!-- 消える7\n隠れる\n-->\n生存行\n"
        )
        s1e = md_comments.strip_html_comments(md1_edge)
        self.assertEqual(s1e.count("\n"), md1_edge.count("\n"))
        for gone in ("消える1", "消える2", "消える3", "消える4", "消える5", "消える6", "消える7", "隠れる"):
            self.assertNotIn(gone, s1e)
        for kept in ("残り1", "残り2", "`<!-- 残る -->`", "`<!-- 残る2 -->`", "の後ろ", "生存行"):
            self.assertIn(kept, s1e)

        # 再現2: 行頭の3連バッククォートのインラインコードをフェンス開始と誤認しない
        md2 = (
            "## 承認待ち\n"
            "```code``` についてのメモ\n"
            "<!-- 書式例\n"
            "- [ ] (2026-12-01検出) MEMORY.md / 「書式例」 / 整理 / 例\n"
            "-->\n"
        )
        stripped2 = md_comments.strip_html_comments(md2)
        self.assertEqual(stripped2.count("\n"), md2.count("\n"))
        self.assertIn("```code``` についてのメモ", stripped2)
        self.assertNotIn("2026-12-01", stripped2)
        cands2 = revalidate.collect_candidates(revalidate.split_sections(md2), "all-active")
        self.assertEqual(cands2, [])

        # 同族2a: 行頭インラインコード＋同行コメント／情報文字列に`を含む行／フェンス終了行の検証
        md2_edge = (
            "```code``` <!-- 同行コメント -->\n"
            "``` `not_fence`\n"
            "<!-- 消えるA -->\n"
            "```python\n"
            "<!-- フェンス内残る -->\n"
            "```not_closing\n"
            "<!-- まだフェンス内 -->\n"
            "```   \t\n"
            "<!-- フェンス外で消えるB -->\n"
            "````\n"
            "```\n"
            "<!-- 4連フェンス内で残る -->\n"
            "````\n"
            "~~~`info`\n"
            "<!-- チルダフェンス内で残る -->\n"
            "~~~not_closing\n"
            "<!-- チルダフェンス継続 -->\n"
            "~~~  \n"
            "<!-- チルダフェンス外で消えるC -->\n"
            "    ```\n"
            "<!-- 4スペース字下げはフェンスではないので消えるD -->\n"
        )
        s2e = md_comments.strip_html_comments(md2_edge)
        self.assertEqual(s2e.count("\n"), md2_edge.count("\n"))
        for gone in ("同行コメント", "消えるA", "消えるB", "消えるC", "消えるD"):
            self.assertNotIn(gone, s2e)
        for kept in (
            "```code```",
            "<!-- フェンス内残る -->",
            "<!-- まだフェンス内 -->",
            "<!-- 4連フェンス内で残る -->",
            "<!-- チルダフェンス内で残る -->",
            "<!-- チルダフェンス継続 -->",
        ):
            self.assertIn(kept, s2e)

        # check_pending 経由でも行番号を壊さず処理できる
        ledger = (
            "## Pending verification\n"
            "```memo``` についての補足\n"
            "未閉じ ` の行 <!-- 書式例\n"
            "- [Fake] status: pending_verification\n"
            "  target: derived/fake.md\n  expect_absent: x\n  expires: 2099-01-01\n"
            "-->\n"
            "- [Real] status: pending_verification\n"
            "  target: derived/real.md\n  expect_absent: y\n  expires: 2099-01-01\n"
        )
        entries = check_pending.parse_pending_section(ledger.splitlines(keepends=True))
        self.assertEqual([e.title for e in entries], ["Real"])
        self.assertEqual(
            entries[0].header_line_idx,
            ledger.splitlines().index("- [Real] status: pending_verification"),
        )

    def test_round3_protected_glob_double_star_consistency(self) -> None:
        # 再現3: ** を含む保護グロブが0階層（直下）でも警告側・保護判定側で一致し、直接上書きされない
        mem_direct = self._write("memory/MEMORY.md", "rule: A\n")
        prot_glob = os.path.join(self.root, "memory", "**", "MEMORY.md")
        prot_json = self._write("protected_glob.json", json.dumps({"protected_globs": [prot_glob]}))

        err = io.StringIO()
        with redirect_stderr(err):
            apply_patch.warn_if_protected_matches_nothing(prot_json)
        self.assertEqual(err.getvalue(), "")

        is_prot, _ = apply_patch.classify_path(mem_direct, prot_json)
        self.assertTrue(is_prot)

        # --apply で直接上書きされずステージされること
        manifest = self._write("manifest_mem.json", json.dumps({
            "entries": [{"path": mem_direct, "replacements": [{"old": "rule: A", "new": "rule: B"}]}]
        }))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(apply_patch.main(["--prepare", manifest]), apply_patch.EXIT_OK)
            self.assertEqual(
                apply_patch.main(["--apply", manifest, "--protected", prot_json, "--staging-dir", self.staging_dir]),
                apply_patch.EXIT_OK,
            )
        self.assertEqual(self._read(mem_direct), "rule: A\n")
        self.assertTrue(os.listdir(self.staging_dir))

        # 同族3a: 1階層・多階層は保護、親や兄弟ディレクトリは非保護
        mem_sub1 = self._write("memory/a/MEMORY.md", "sub1\n")
        mem_sub2 = self._write("memory/a/b/MEMORY.md", "sub2\n")
        mem_parent = self._write("MEMORY.md", "parent\n")
        mem_sibling = self._write("memory2/MEMORY.md", "sibling\n")
        self.assertTrue(apply_patch.classify_path(mem_sub1, prot_json)[0])
        self.assertTrue(apply_patch.classify_path(mem_sub2, prot_json)[0])
        self.assertFalse(apply_patch.classify_path(mem_parent, prot_json)[0])
        self.assertFalse(apply_patch.classify_path(mem_sibling, prot_json)[0])

        # 同族3b: 末尾 ** で空ディレクトリしかない場合は警告を出し、ファイルができれば警告なし＋保護
        empty_dir = os.path.join(self.root, "empty_mem")
        os.makedirs(empty_dir, exist_ok=True)
        prot_tail = self._write("protected_tail.json", json.dumps({
            "protected_globs": [os.path.join(empty_dir, "**")]
        }))
        err = io.StringIO()
        with redirect_stderr(err):
            apply_patch.warn_if_protected_matches_nothing(prot_tail)
        self.assertIn("1件もマッチしません", err.getvalue())

        deep_file = self._write("empty_mem/sub/note.md", "hello\n")
        err = io.StringIO()
        with redirect_stderr(err):
            apply_patch.warn_if_protected_matches_nothing(prot_tail)
        self.assertEqual(err.getvalue(), "")
        self.assertTrue(apply_patch.classify_path(deep_file, prot_tail)[0])

        # 同族3c: 複数 ** と単一 *（階層跨ぎ禁止）の整合
        multi_pat = os.path.join(self.root, "multi", "**", "sub", "**", "MEMORY.md")
        self.assertTrue(apply_patch.match_protected_glob(os.path.join(self.root, "multi/sub/MEMORY.md"), multi_pat))
        self.assertTrue(apply_patch.match_protected_glob(os.path.join(self.root, "multi/x/sub/y/z/MEMORY.md"), multi_pat))
        self.assertFalse(apply_patch.match_protected_glob(os.path.join(self.root, "multi/x/MEMORY.md"), multi_pat))

        single_star_pat = os.path.join(self.root, "memory", "*", "MEMORY.md")
        self.assertTrue(apply_patch.match_protected_glob(mem_sub1, single_star_pat))
        self.assertFalse(apply_patch.match_protected_glob(mem_sub2, single_star_pat))
        self.assertFalse(apply_patch.match_protected_glob(mem_direct, single_star_pat))

        # 同族3d: シンボリックリンク経由でも警告側・保護判定側が一致
        link_dir = os.path.join(self.root, "memory_link")
        os.symlink(os.path.join(self.root, "memory"), link_dir)
        prot_link = self._write("protected_link.json", json.dumps({
            "protected_globs": [os.path.join(link_dir, "**", "MEMORY.md")]
        }))
        err = io.StringIO()
        with redirect_stderr(err):
            apply_patch.warn_if_protected_matches_nothing(prot_link)
        self.assertEqual(err.getvalue(), "")
        self.assertTrue(apply_patch.classify_path(mem_direct, prot_link)[0])
        self.assertTrue(apply_patch.classify_path(os.path.join(link_dir, "MEMORY.md"), prot_json)[0])


if __name__ == "__main__":
    unittest.main()
