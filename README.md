# query_any

ローカルファイル(md / txt / pdf / Office など)を横断検索するための検索エンジン。
ファイル名の即時検索(Everything 風)、全文検索、AI(ベクトル)によるセマンティック検索を組み合わせ、
CLI・Raycast 拡張・MCP サーバーから使えるようにすることを目指す。

## フォルダ構成

- `src/` — 本体のソースコード
- `tests/` — テスト
- `scripts/` — 開発・運用用スクリプト
- `docs/` — 共有する設計ドキュメント
- `raycast/` — Raycast 拡張(TypeScript)
- `.local/` — ローカル専用(git 管理外)。調査メモは `.local/research/` に置く

## 使い方(開発中)

現在は、登録したディレクトリの全文検索・意味検索・ハイブリッド検索・ファイル名検索、動作確認用の GUI、MCP サーバーまで動く。検索の対象は登録したディレクトリだけで、OS の検索機能には頼らない。設計は [docs/design.md](docs/design.md) を参照。

```bash
uv sync
uv run qany source add ~/Documents/notes   # 中身を索引するディレクトリを登録
uv run qany index                          # 索引を作成・更新(変更があったファイルだけ処理。埋め込みも計算する)
uv run qany search 契約 更新               # 語の一致で検索(--json、--ext pdf,md、-n 件数)
uv run qany search 猫の目線で書かれた小説 --kind hybrid   # 意味の近さも使って検索(--kind semantic で意味のみ)
uv run qany search 似た文書が多い中から正確に探したい質問 --deep   # 深いモード: ハイブリッド検索の上位を、再ランキング用のモデルで並べ直す(1 回に 1 秒以上余計にかかる)
uv run qany get path/to/file.pdf --page 3  # 抽出済みテキストを表示
uv run qany search 報告書 --kind name      # ファイル名・フォルダ名で検索(登録ディレクトリの中。中身を読めない形式も対象)
uv run qany source add ~ --names-only      # 広い範囲を、名前だけ索引する(中身は読まない)
uv run qany status                         # 索引の状態
uv run qany serve                          # 常駐させる: モデルを保持して検索を速くし、ファイルの変更を自動で索引に反映する
uv run qany gui                            # serve と同じものを起動して、検索画面をブラウザで開く
uv run qany mcp                            # MCP サーバーとして起動(stdio。AI エージェントから使う)
uv run pytest                              # テスト
```

索引は `~/.local/share/query_any/index.sqlite` に作られる。

`qany serve`(または `qany gui`)を動かしているあいだは、`qany search --kind hybrid` や `--deep` がそのプロセスのモデルを使うので、1 回 0.3 秒ほどで返る(動かしていないと、毎回モデルを読み込んで数秒かかる)。
文書を足したり書き換えたりすると、2 秒ほどで索引に反映される。

意味検索は、埋め込みモデル(既定は `cl-nagoya/ruri-v3-30m`)をこの Mac の上で動かす。
使う前に、モデルを Hugging Face から取得して ONNX に変換しておく。
ONNX にすると、検索のたびのモデルの準備が 0.3 秒ほどで済み、デーモンなしでもハイブリッド検索が 1 回 0.4 秒ほどで返る。

```bash
uv run qany model convert   # 最初と、設定でモデルを変えたときに 1 回。数十秒かかる。~/.local/share/query_any/models/ に置かれる
```
外部と通信するのは、このコマンドでモデルを取得するときだけ。
検索と索引作成は手元のモデルだけで動き、ファイルの中身を外部に送ることはない。
深いモードは、再ランキング用のモデル(既定は `cl-nagoya/ruri-v3-reranker-310m`、約 1.2GB)を同じくこの Mac の上で動かす。

## ワークスペース

登録ディレクトリと索引を、用途ごとに分けて管理できる(venv や conda の環境にあたる)。何もしなければ、`default` という 1 つのワークスペースを使う。

```bash
uv run qany workspace create work            # 作る
uv run qany -w work source add ~/work/docs   # -w で、その 1 回だけ指定する
uv run qany -w work index
uv run qany -w work search 見積もり

uv run qany workspace use work               # 既定にする(どのターミナルでも、GUI や Raycast でも)
uv run qany workspace link work              # このフォルダとその下では work を使う(.qany ファイルを書く)
uv run qany workspace list                   # 一覧と、いま選ばれているもの
uv run qany workspace current                # いま選ばれているものと、その理由
```

どのワークスペースを使うかは、`-w`、環境変数 `QANY_WORKSPACE`、フォルダの `.qany` ファイル、`qany workspace use` で選んだ既定、の順で決まる。

conda のようにターミナル単位で切り替えたいときは、`.zshrc` に次の 1 行を足す。

```bash
eval "$(qany shell-init)"
```

以後、`qany activate work` と `qany deactivate` が使える。

デーモン(`qany serve`)は 1 つで全ワークスペースを受け持つ。GUI では画面上部のメニューで、Raycast では「Switch Workspace」コマンドで切り替える。
MCP サーバーは、`qany -w work mcp` のように起動時に固定する(エージェントは、ほかのワークスペースを検索できない)。

## MCP サーバー

AI エージェントから、`search`(中身の検索。既定はハイブリッド)、`find_files`(ファイル名検索)、`get`(本文の取得)、`status` の 4 つのツールを使える。
起動したままモデルを保持するので、2 回目以降の意味検索は 0.1 秒前後で返る。

```bash
claude mcp add qany -- uv run --project /path/to/query_any qany mcp   # Claude Code に登録する例
```

ほかのクライアントでは、コマンドに `uv`、引数に `run --project /path/to/query_any qany mcp` を指定する。

このリポジトリを Claude Code で開いた場合は、`.mcp.json` によって `qany` サーバーが使える(初回に許可を求められる)。

### 手元の文書で試す

`documents/` は git 管理外のフォルダで、自分の文書を置いて試すために使う。

```bash
mkdir -p documents                               # 試したい文書をここに置く
uv run qany source add documents --name documents   # 初回だけ
uv run qany index                                # 文書を足したり変えたりしたら実行する
```

## Raycast 拡張

`raycast/` に、Raycast から検索する拡張がある。常駐デーモン(`qany serve`)に検索を頼むので、先にデーモンを動かしておく。

```bash
cd raycast
npm install
npm run dev      # Raycast に開発用の拡張として読み込む。以後は Raycast で「Search Files」を実行する
```

検索方式(ハイブリッド、深いモード、全文、意味、ファイル名)は、検索欄の右のメニューで切り替える。
Enter で開く、⌘Enter で Finder に表示、⌘⇧C でパスをコピー。

## テスト用データセット

公開ライセンスの文書 163 件(小説、設計書、仕様書、政府文書。txt / md / pdf / docx / pptx / xlsx / html / epub)を
取得して、検索の品質を確かめられる。文書そのものはリポジトリに含めず、一覧だけを管理する。
互いに似た文書を多く含み、一部はファイル名から中身が分からない名前にしてある。

```bash
uv run python scripts/fetch_dataset.py   # datasets/manifest.toml の文書を datasets/corpus/ に取得(約 43MB)
uv run python scripts/eval_queries.py    # datasets/queries.toml の正解付きクエリ 174 件を実行し、種類別に 1 位の件数・上位 5 件の件数・MRR を表示
uv run python scripts/eval_queries.py --kind hybrid   # ハイブリッド検索で評価(--kind semantic も可)
```

評価用の索引は `datasets/index.sqlite` に作られ、普段使う索引とは別になる。
同じ索引を CLI や GUI で試すには、`QANY_DB=datasets/index.sqlite uv run qany gui` のように指定する。
