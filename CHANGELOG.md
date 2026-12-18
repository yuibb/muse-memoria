# Changelog

## [0.1.1]（2026-12-18、導入者フィードバック対応）

- `revalidate.py` / `check_pending.py` が HTML コメント内の書式例を実エントリとして解釈してしまう問題を修正。雛形（`templates/candidates.md`、`templates/open_findings.md`）をそのままコピーしても、初回実行でエラー・要確認にならなくなった。
- `templates/protected.json` の初期値をプレースホルダから `~/AGENTS.md` と `~/MEMORY.md`（ホーム相対）へ変更し、初期状態でも保護が効くようにした。
- BM25 のみの検索で、一致しなかったチャンク（スコア 0）が結果上位に並ぶ問題を修正。スコア 0 のチャンクは結果に含めない。
- README に、BM25 のみで導入した場合の性能の目安（フィクスチャベンチと小規模コーパスでの実測）を追加。
- README 冒頭に、本リポジトリが Git の SHA-256 形式であることと、`actions/checkout` が使えない旨の注意を追加。

## [0.1.0]（初版）

- ライセンスを MIT License に決定し、`LICENSE` を配置。
- リポジトリ構成の整理: 設計文書を `docs/` へ集約し、`_draft` 接尾辞を撤去。β経緯文書は公開パッケージに含めない。
- `memory-corpus-search` の単体導入を可能にした: 予約枠ゲートの較正手順と既知の限界を、モジュール内の `memory-corpus-search/references/calibration-and-limits.md` へ移設し、モジュール外参照を解消。
- README に機能・依存マトリクスと英語サマリを追加し、「標準ライブラリのみ」の適用範囲（コア＋BM25）を明示。
- `THIRD_PARTY_NOTICES.md`（任意モデル・任意依存のライセンス境界）、`SECURITY.md`（運用上の安全前提）を追加。
- `.gitignore` / `.gitattributes` / 最小 CI（`.github/workflows/ci.yml`）を追加し、`__pycache__` の混入を除去。
- 自己点検チェックリストに「検索の健康状態とベンチ」の項目を追加（12 項目化）。
- 公開直前の敵対的監査での修正: `memory-corpus-search/SKILL.md` の BM25 フォールバック記述を実装（fail-fast）に合わせて修正し、モジュール外参照の条件を明記。`tests_package.py` が検索モジュール未導入（単体導入）でも落ちないようガードを追加。`apply_patch.py` に protected.json のプレースホルダ残留警告を追加。予約枠ゲート見出しの内部世代名表記を除去し、`THIRD_PARTY_NOTICES.md` に代替プロファイル用モデルを追記。経緯文書のステータス表記と体裁を整備。
- 監査ラウンド2での修正: `docs/SPEC.md` §10 と `docs/ACTION_SUMMARY.md` の収録範囲・公開決定の記述を現行に更新。`revalidate.py` で複数引用の一部消失を「判定保留」に倒すよう変更し、対象セクション不在時の警告を追加。`check_pending.py` の `--mark` がインデント行の `status:` を書き換えられない問題、不正な `--today` で落下する問題、空白ゆれに弱い一致判定を修正（終了コードは「台帳自体が読めない場合のみ 1、エントリ単位の error は summary 件数で報告」という契約を docstring に明記）。`verify_quotes.py` の短い引用での N-gram 長不一致を修正。`check_ledger.py` の表アラインメント行（`:---`）誤認とディレクトリ不在時の落下を修正。`apply_patch.py` に任意の `--root` 境界オプションを追加。CI にフィクスチャコマンド一式と単体導入テスト、パスガードの対象拡張を追加。README の導入手順が `examples/manifest.json` を書き換えないようコピー実行に変更。
- 監査ラウンド3（ブロッカーなし判定）後の仕上げ: ラウンド2修正分の回帰テストを `tests_package.py` に追加（計6テスト）。README に読み方の道案内、未収録範囲の明示、フィクスチャ先行の案内、サンプル実行時の警告の注記を追加。`check_pending.py` の表記ゆれ（`status :`）許容と人間向けサマリへの mark 失敗表示、台帳ファイル不在時の `check_ledger.py` の ERROR 化を実施。
- 監査ラウンド4（最終確認）での微修正: `check_pending.py` の見出し行側の `status :` 表記ゆれ対応（残っていた1箇所）と、その回帰ケースをテストに追加。
- README を「概要 → 他のツールとの比較 → 導入法 → 詳細」の読み順に再構成し、比較表とこだわり（理由を残す圧縮・fail-fast・ハッシュゲート・出口再検証など）を新設。リポジトリ名 Muse Memoria に合わせてタイトルを更新。
- README の文章推敲（外部レビュー反映）: 長文の分割、用語の初出への言い換え添え、言い回しの重複解消。あわせて `docs/SYSTEM_OVERVIEW.md` 冒頭の下書き注記を公開向けの位置づけ文に更新し、`docs/ADOPTION_FLOW.md` の見出し「3モード」を実態の「4つの分岐」に修正、表中の固有名詞を汎用表記へ変更。
- 用語の差し替え: 日本語表記の「正本」を「本体」に統一（ファイル名と `canonical` 等のコード値は変更なし）。
- 文体の統一: `docs/SYSTEM_OVERVIEW.md` と `docs/ADOPTION_FLOW.md` の常体混在を、パッケージ標準の敬体へ統一。`docs/ACTION_SUMMARY.md` 冒頭の収録範囲注記を2段落に分割。

## 開発経緯

本パッケージはクローズドβ（他環境での並行導入評価）を経て公開準備に入ったものです。βでの設計判断と実測の経緯文書は、公開パッケージには含まれません。
