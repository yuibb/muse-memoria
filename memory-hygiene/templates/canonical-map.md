# 本体マップ（canonical-map.md）

各領域の「本体（Single Source of Truth）」と「写し（派生・索引・要約）」の対応表です。

| 領域 | 本体（1箇所だけの真実） | 写し・派生先 | 更新規約 |
|---|---|---|---|
| 基本ルール・方針 | `<memory-root>/AGENTS.md` | `<memory-root>/MEMORY.md` | 本体変更時に索引を同期 |
| 長期メモリ索引 | `<memory-root>/MEMORY.md` | 派生要約ファイル | 本体修正後、派生層の残存を `check_pending.py` で確認 |
| 日次ノート | `<memory-root>/memory/YYYY-MM-DD.md` | なし（追記・事実記録層） | 原則お掃除対象外（参照のみ） |
| ゴール定義 | `<memory-root>/goals/<slug>/GOAL.md` | `<memory-root>/goal_inventory.md` | 状態変更時に棚卸し台帳へ反映 |
| カスタムスキル | `<skills-dir>/<name>/SKILL.md` | `<memory-root>/asset-ledger.md` | 追加・削除時に `check_ledger.py` で突合 |
| お掃除候補キュー | `<memory-root>/candidates.md` | なし（一時作業キュー） | 検索のデフォルト対象外（`ephemeral`） |
