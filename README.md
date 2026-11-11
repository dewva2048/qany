# query_any

ローカルファイル(md / txt / pdf / Office など)を横断検索するための検索エンジン。
ファイル名の即時検索(Everything 風)、全文検索、AI(ベクトル)によるセマンティック検索を組み合わせ、
CLI・Raycast 拡張・MCP サーバーから使えるようにすることを目指す。

## フォルダ構成

- `src/` — 本体のソースコード
- `tests/` — テスト
- `scripts/` — 開発・運用用スクリプト
- `docs/` — 共有する設計ドキュメント
- `.local/` — ローカル専用(git 管理外)。調査メモは `.local/research/` に置く

## 使い方(開発中)

現在は、登録したディレクトリの全文検索まで動く。設計は [docs/design.md](docs/design.md) を参照。

```bash
uv sync
uv run qany source add ~/Documents/notes   # 中身を索引するディレクトリを登録
uv run qany index                          # 索引を作成・更新(変更があったファイルだけ処理)
uv run qany search 契約 更新               # 検索(--json、--ext pdf,md、-n 件数)
uv run qany get path/to/file.pdf --page 3  # 抽出済みテキストを表示
uv run qany status                         # 索引の状態
uv run pytest                              # テスト
```

索引は `~/.local/share/query_any/index.sqlite` に作られる。
