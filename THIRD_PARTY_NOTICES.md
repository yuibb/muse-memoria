# 使用ライブラリと Third-Party Notices

本パッケージが使うライブラリの一覧です。コア機能は Python 標準ライブラリのみで動作し、外部パッケージは任意機能（埋め込み／再ランキング／YAML 形式の設定ファイル）でのみ必要です。本リポジトリは外部のモデル重みやライブラリを同梱しません。任意依存を使う場合は、利用者が各配布元から別途取得し、各配布元のライセンスに従って利用してください。本パッケージ自体のライセンスは、同梱しない外部コンポーネントのライセンス条件を変えるものではありません。

## Python 標準ライブラリ（コア・必須）

スクリプト群が実際に import している標準モジュール（Python 本体の PSF License に従います）:

| 用途 | モジュール |
| :--- | :--- |
| CLI・入出力 | `argparse`, `sys`, `io`, `contextlib` |
| ファイル・パス操作 | `os`, `pathlib`, `stat`, `tempfile`, `fnmatch` |
| テキスト・データ処理 | `re`, `json`, `unicodedata`, `difflib`, `collections`, `bisect` |
| ハッシュ・時刻 | `hashlib`, `datetime`, `time` |
| 型・数値 | `dataclasses`, `typing`, `math` |
| プロセス・テスト | `subprocess`, `unittest` |

## 任意依存パッケージ（利用者導入）

埋め込み／再ランキングを使う場合のみ必要です（`memory-corpus-search/requirements-optional.txt`）。BM25 モードでは不要です。

| パッケージ | 用途 | ライセンス |
| :--- | :--- | :--- |
| `numpy` | ベクトル演算（埋め込み・再ランキング） | BSD 系ライセンス |
| `onnxruntime` | 埋め込み／再ランキングモデルの推論 | MIT License |
| `tokenizers` | 埋め込みモデルのトークナイズ | Apache License 2.0 |
| `PyYAML`（条件付き） | 設定ファイルを YAML 形式で書く場合のみ（JSON 形式なら不要。必要になった時点で読み込まれます） | MIT License |

各パッケージのライセンス全文は、それぞれの配布物に含まれます。

## 任意モデル（利用者配置）

| モデル | 用途 | 配布元 | ライセンス（配布元の表記） |
| :--- | :--- | :--- | :--- |
| `intfloat/multilingual-e5-small` | 埋め込み（ハイブリッド検索） | Hugging Face: intfloat/multilingual-e5-small | MIT License |
| `bge-reranker-v2-m3` | クロスエンコーダ（予約枠ゲート／リランキング） | Hugging Face: BAAI/bge-reranker-v2-m3 | Apache License 2.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | 埋め込み（代替プロファイル `generic-minilm-onnx` 用） | Hugging Face: sentence-transformers/all-MiniLM-L6-v2 | Apache License 2.0 |

- モデルは公式配布元から取得し、可能ならハッシュ等で真正性を確認してください。
- 表のライセンスは配布元のモデルカード等の表記に基づきます。利用前に配布元で最新の条件を確認してください。
