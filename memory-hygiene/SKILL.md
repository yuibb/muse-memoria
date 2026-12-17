---
name: memory-hygiene
description: Markdown ベースのメモリお掃除ルーチン（候補キューの出口再検証 S2、引用実在ゲート、TOCTOU 防止ハッシュゲート適用、pending verification、資産台帳突合、自己点検）を実行するためのコアスキル。
---

# Memory Hygiene（メモリお掃除コア）

フラットな Markdown ファイル群で管理されるメモリについて、陳腐化・重複・矛盾・派生層ゾンビを安全に検出・検証・修正するための手順とスクリプト群です。

## 前提

- **フラットな Markdown メモリ**: `<memory-root>` 配下に `MEMORY.md`、日次ノート、ゴール定義、スキル定義などが Markdown で置かれていること。
- **本体マップ（Canonical Map）**: 各領域の「本体（1箇所だけの真実）」と「写し（派生・要約）」の対応関係を定義し、写しの更新漏れや本体逆転を防ぐこと（詳細は `references/canonical-map-guide.md`）。
- **環境非依存**: 特定の承認 UI・クレーム基盤・外部バックアップサービス・ネットワーク隔離に依存しません。外部連携は `references/adapters.md` を参照してください。

## ワークフロー

1. **候補キューの記録（`templates/candidates.md`）**
   - 検出した陳腐化・矛盾・重複候補を「未提案」セクションに記録し、提示対象を「承認待ち」へ移す。
2. **出口再検証（S2: `scripts/revalidate.py`）**
   - 提示・適用直前に、`candidates.md` 内の引用・frontmatter が対象ファイルにまだ存在するか機械照合する。
   - 「対象消失の疑い」「判定保留」が付いた全行は必ず実ファイルを目視確認する。
3. **承認境界の確認（`references/tiers.md`）**
   - **Tier A**（本体を変更しない読み取り・索引更新・pending 検証）は自動実行可。
   - **Tier B**（本体・意思決定記録の変更）はユーザー承認と適用前スナップショットが必須。
4. **適用前スナップショットとハッシュゲート適用（`scripts/apply_patch.py`）**
   - 変更対象ファイルのバックアップ（ローカルコピー等）を取ったうえで、マニフェストに対し `--prepare` → `--apply` を実行し、TOCTOU（途中書き換え）を exit 2 で遮断する。
   - 保護対象ファイル（`templates/protected.json`）は自動で `--stage` 扱いとなる。
   - 書き込み前の引用実在確認には `scripts/quote_gate.py` を併用できる。
5. **派生層ゾンビの事後検証（`scripts/check_pending.py`）**
   - 派生ファイルに古い表現が残っていないかを `open_findings.md` の `## Pending verification` 節で追跡し、消滅確認後に自動クローズする。
   - 終了コードは「台帳が読めない場合のみ 1」が契約。判定結果は終了コードではなく、出力 JSON の `summary`（特に `error` と `zombie_alert` の件数）を必ず確認すること。
6. **定期自己点検（`references/self-review-checklist.md`）**
   - 11 項目（＋検索モジュール併用時の拡張1項目）のチェックリストと `scripts/check_ledger.py` でキュー・台帳・本体マップの健全性を点検する。
