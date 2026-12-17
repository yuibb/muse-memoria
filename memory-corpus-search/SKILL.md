---
name: memory-corpus-search
description: kind × authority 分類に基づき、一時キュー・アーカイブ・派生要約をデフォルト除外しつつ、必要なときだけオプトインで掘り起こせるコーパス検索スキル。埋め込みモデルなしの環境でも BM25 のみ（Python 標準ライブラリのみ）で動作する。
---

# Memory Corpus Search（構造化コーパス検索）

Markdown ベースのメモリ群を `kind`（種別）と `authority`（権威レベル）で分類して索引化し、ノイズを抑えた検索とベンチマークを行うスキルです。

## kind × authority の考え方

`templates/corpus.json` で各ソースに `kind` と `authority` を付与します。

- **kind（種別）**: `memory`（索引）、`journal`（日次ノート）、`goal`（ゴール定義）、`ledger`（台帳）、`log`（改善・点検ログ）、`skill`（スキル定義）、`queue`（候補・所見キュー）、`derived`（派生要約）
- **authority（権威レベル）**:
  - `canonical`: 本体・一次記録（通常の検索対象）
  - `ephemeral`: 一時キュー（`candidates.md` 等）。`--kind` 明示時のみ検索対象
  - `archived`: クローズ済みゴール等。`--include-archived` 指定時のみ検索対象
  - `derived`: 派生要約・分析。`--include-derived` 指定時のみ検索対象

## デフォルト除外とオプトイン掘り起こし

- **通常検索**: `canonical` のみを対象とし、同一ファイルからの結果集中を防ぐ per-file cap（上位 `ceil(top/2)` 件）を適用します。引用符（`"..."` / `「...」`）を含むクエリは完全一致チャンクを優先ブーストします。
- **オプトイン掘り起こし**: `--include-archived` や `--include-derived` を付けると、該当 authority の上位チャンクを結果に予約枠として差し込みます。
- **リンク展開（`--expand`）**: 上位ヒット内の Markdown リンクや本体マップ上の関連ファイルへ1ホップ展開します。

## 予約枠ゲート

掘り起こし対象の層のチャンクが予約枠に入るかどうかは、設定 `reserve_gate` で選べる2つの判定方式のどちらかで決まります。

- `dense`（既定）: 埋め込みの類似度と背景からの突出度（margin）で判定します。較正手順と既知の限界は `references/calibration-and-limits.md` を参照してください。
- `cross_encoder`（推奨）: dense 判定（パラメータは既定値に固定）とクロスエンコーダ（再ランキングモデル）の判定の OR で決まります。跨言語クエリや要約系チャンクなど、dense で取りこぼしやすい正例を拾い上げます。ローカルの再ランキングモデル（約570MB）の配置が必要です。モデルが無い・壊れている場合は、無言で dense に落とさずエラーで止まります（fail-fast）。

どちらの方式でも、予約枠は層ラベル付きで層あたり最大2件までに制限されます。誤通過・取りこぼしの既知のクラスは `references/calibration-and-limits.md` の「既知の限界」に明記されています。

## BM25 モードとハイブリッドモード

- **BM25 のみ（標準ライブラリ完結）**: `--no-embed`（または `--mode bm25`）を指定した場合に、BM25 のみで動作します。埋め込み依存（`numpy` / `onnxruntime` / `tokenizers` または `model/`）が無い環境でハイブリッドモードを起動すると、自動ではフォールバックせず **fail-fast で終了** します（無言の精度劣化を防ぐため）。BM25 で動かす場合はフラグを明示してください。
- **ローカル埋め込みハイブリッド**: 任意のローカル埋め込みモデルを配置した場合は、BM25 とベクトル検索を RRF（k=60）で統合できます。ネットワーク隔離が必要な場合は、フルパッケージ同梱の `memory-hygiene/references/adapters.md` を参照してください（本モジュール単体で導入した場合は、隔離は環境側で用意する任意対策です）。

## ベンチの回し方

1. `templates/corpus.json` を自分の `<memory-root>` に合わせて配置します。
2. インデックスを更新します:
   ```bash
   python3 scripts/memory_search.py --root <memory-root> --corpus <corpus.json> update --no-embed
   ```
3. `bench/queries.jsonl`（期待マーカーや除外ソースを定義した JSONL）を用意し、ベンチを実行します:
   ```bash
   python3 bench/run_bench.py --root <memory-root> --corpus <corpus.json> --queries bench/queries.jsonl --no-embed
   ```
