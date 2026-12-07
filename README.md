# query_any

ローカルファイル(md / txt / pdf / Office など)を横断検索するための検索エンジン。
語の一致で探す全文検索、AI の埋め込みで意味の近さを探す意味検索、その 2 つを組み合わせたハイブリッド検索、ファイル名検索を、CLI・ブラウザの検索画面・Raycast・MCP サーバー(AI エージェント)から使える。

- 検索の対象は、自分で登録したディレクトリだけ。OS の検索機能(Spotlight など)には頼らない。
- AI のモデルは手元のコンピューターの上で動かす。ファイルの中身やクエリを外部に送ることはない。

設計は [docs/design.md](docs/design.md)、既知の問題は [docs/known-issues.md](docs/known-issues.md)、今後の候補は [docs/roadmap.md](docs/roadmap.md) を参照。

## できること

| 機能 | 内容 |
|---|---|
| 索引の作成 | 登録したディレクトリの文書からテキストを取り出し、全文検索の索引と埋め込みを作る。2 回目以降は、変わったファイルだけ処理する |
| 4 つの検索方式 | ハイブリッド検索、全文検索、意味検索、ファイル名検索。ハイブリッド検索には、再ランキングで並べ直す「深いモード」がある |
| 本文の取得 | 索引した文書の抽出済みテキストを、ページや行の範囲を指定して取り出す |
| 常駐デーモン | モデルを読み込んだままにして検索を速くし、ファイルの変更を自動で索引に反映する |
| 検索画面(GUI) | Everything 風の画面をブラウザで開く |
| Raycast 拡張 | Raycast から検索し、ワークスペースを切り替える |
| MCP サーバー | AI エージェントに、検索・ファイル名検索・本文取得・状態確認の 4 つのツールを渡す |
| ワークスペース | 登録ディレクトリと索引を、用途ごとに分けて持つ |

### 読める形式

| 種類 | 拡張子 |
|---|---|
| 文書 | pdf、docx、doc、odt、rtf、pptx、ppt、odp、xlsx、xls、ods、html、htm、epub、eml、msg |
| Markdown | md、markdown、mdx |
| テキスト | txt、text、log、rst、org、adoc、tex、csv、tsv、json、jsonl、yaml、yml、toml、ini、cfg、conf、xml |
| ソースコード | py、js、jsx、ts、tsx、mjs、cjs、rb、go、rs、java、kt、swift、c、h、cc、cpp、hpp、cs、php、lua、r、scala、dart、sql、sh、bash、zsh、fish、ps1、bat、css、scss、vue、svelte |

- PDF とスライド(pptx、ppt、odp)はページ単位で、それ以外は行単位で、一致した場所を返す。
- テキストは UTF-8 のほか Shift_JIS(cp932)も読める。HTML は文書内の文字コード指定に従う。
- 画像の中の文字、スキャンした PDF(OCR)は読めない。
- ファイル名検索は、中身を読めない形式も含めて、すべてのファイルとフォルダが対象。

## 準備

Python 3.12〜3.14 と [uv](https://docs.astral.sh/uv/) が要る(ONNX Runtime が 3.15 に未対応のため、3.15 では動かない。リポジトリの `.python-version` で 3.14 を指定している)。
動作を確かめているのは macOS(Apple シリコン)だけ。Windows と Linux は、コードは一部対応しているが試していない。

```bash
git clone https://github.com/dewva2048/qany.git
cd qany
uv sync                     # 依存をインストール(PyTorch と ONNX Runtime を含む)
uv run qany model convert   # モデルを取得して ONNX に変換する(最初と、設定でモデルを変えたときに 1 回。数十秒〜数分)
```

- 意味検索の埋め込みモデルは `cl-nagoya/ruri-v3-30m`、深いモードの再ランキング用のモデルは `cl-nagoya/ruri-v3-reranker-310m`(約 1.2GB)が既定。
- `qany model convert` は、モデルを Hugging Face から取得し、`~/.local/share/query_any/models/` に ONNX 形式で置く。外部と通信するのは、このときだけ。`--embedding` / `--rerank` で片方だけ変換できる。
- 検索や索引作成のときは手元のモデルを読むだけで、取得はしない。取得していないモデルを使おうとすると、`qany model convert` を実行するよう求めるエラーになる。
- ONNX に変換したモデルは、検索のたびの準備が 0.3 秒ほどで済み、デーモンなしでもハイブリッド検索が 1 回 0.4 秒ほどで返る(PyTorch だけだと数秒かかる)。

## 基本の使い方

```bash
uv run qany source add ~/Documents/notes   # 中身を索引するディレクトリを登録する
uv run qany index                          # 索引を作る・更新する(埋め込みも計算する)
uv run qany search 契約 更新               # 全文検索
uv run qany search 猫の目線で書かれた小説 --kind hybrid   # ハイブリッド検索
uv run qany get ~/Documents/notes/report.pdf --page 3     # 抽出済みテキストを表示する
uv run qany status                         # 索引の状態
```

`uv run` を付けずに `qany` と打ちたいときは、このリポジトリの `.venv/bin` を PATH に入れる。

### 検索方式

| 方式 | 指定 | 何をするか |
|---|---|---|
| 全文検索 | `--kind text`(CLI の既定) | 語がそのまま含まれる文書を探す。空白で区切った語をすべて含む文書が対象で、書いた語順どおりに出てくる文書を上にする |
| 意味検索 | `--kind semantic` | クエリと本文を埋め込みに変えて、意味の近い文書を探す。言い換えや、日本語で英語の文書を探す場合にも当たる |
| ハイブリッド検索 | `--kind hybrid` | 全文検索と意味検索の順位を統合する(RRF)。たいていの検索ではこれが最も当たる。GUI・Raycast・MCP の既定 |
| 深いモード | `--deep` | ハイブリッド検索の上位 10 件を、クエリと本文を一緒に読むモデル(再ランキング)で並べ直す。似た文書が多いときに正確になるが、1 回に 1 秒ほど余計にかかる |
| ファイル名検索 | `--kind name` | 登録ディレクトリの中のファイル名・フォルダ名を探す。空白で区切った語をすべて含む名前が対象。大文字と小文字は区別しない |

評価用の 174 クエリでは、正解が 1 位に来た件数が、全文検索 45、意味検索 120、ハイブリッド検索 125 だった(詳しくは [docs/design.md](docs/design.md) の 10 章)。

## コマンド一覧

すべてのコマンドに `-w NAME`(ワークスペースの指定)を付けられる。多くのコマンドは `--json` で機械向けの出力を返す。

| コマンド | 内容 | 主なオプション |
|---|---|---|
| `qany source add <dir>` | 中身を索引するディレクトリを登録する | `--name 名前`(既定はディレクトリ名)、`--names-only`(名前だけを索引し、中身は読まない。ホーム全体のような広い範囲向け) |
| `qany source list` | 登録ディレクトリの一覧 | |
| `qany source remove <名前かパス>` | 登録を外し、その索引を消す(文書には触らない) | |
| `qany index` | 索引を更新する。変わったファイルだけ処理し、続けて埋め込みも計算する | `--full`(全ファイルを読み直す)、`--source 名前`、`--no-embed`(埋め込みを計算しない) |
| `qany search <クエリ>` | 検索する | `--kind text\|semantic\|hybrid\|name`、`--deep`、`-n 件数`(既定 10)、`--source 名前`、`--ext pdf,md`、`--only-in DIR`(ファイル名検索で、その下だけ)、`--no-daemon`(デーモンを使わない) |
| `qany get <パス>` | 抽出済みテキストを表示する | `--page N`、`--lines A-B` |
| `qany status` | 登録ディレクトリ、ファイル数、形式ごとの件数、埋め込みの進み具合、読めなかったファイル | |
| `qany serve` | 常駐デーモンを起動する | `--port N`(既定 8765。0 で空いているものを選ぶ)、`--no-watch`(変更を監視しない) |
| `qany gui` | デーモンを起動して、検索画面をブラウザで開く | `--port N`、`--no-open`、`--no-watch` |
| `qany mcp` | MCP サーバーとして起動する(stdio) | |
| `qany model convert` | モデルを取得して ONNX に変換する | `--embedding`、`--rerank` |
| `qany workspace ...` | ワークスペースの操作(下の「ワークスペース」を参照)。`qany ws` とも書ける | |
| `qany shell-init` | `qany activate` / `qany deactivate` を使うためのシェル関数を出力する | |

### 索引の対象から外すもの

既定では、次のものを索引しない。

- `.git/`、`node_modules/`、`__pycache__/`、`.venv/`、`venv/`、`dist/`、`build/`、`target/`、`*.lock`、`*.min.js`、`*.min.css`
- 隠しファイルと隠しフォルダ
- `.gitignore` で除外されているもの(入れ子の `.gitignore` も見る)
- 50MB を超えるファイル
- `--names-only` でホームを登録したときの `~/Library/`

どれも設定ファイルで変えられる(下の「設定」を参照)。

## 常駐デーモン(`qany serve`)

作業のあいだ動かしておくプロセス。

- **モデルを保持する。** CLI の `qany search` は、デーモンが動いていれば検索をデーモンに頼むので、ハイブリッド検索が 1 回 0.3 秒ほど、深いモードが 1.6 秒ほどで返る。動いていなければ、自分でモデルを読み込む。
- **ファイルの変更を監視する。** 登録ディレクトリで文書を足したり書き換えたり消したりすると、変更が 2 秒止まったところで索引と埋め込みを更新する。
- **1 つで全ワークスペースを受け持つ。**
- `127.0.0.1` だけで待ち受け、起動のたびに作る合言葉を付けたリクエストだけを受け付ける。接続情報は `~/.local/share/query_any/daemon.json`(本人だけが読める)に書く。
- 止めるときは Ctrl+C。

## 検索画面(`qany gui`)

`qany serve` と同じものを起動して、検索画面をブラウザで開く。

- 検索方式(ハイブリッド検索、全文検索、意味検索、ファイル名検索)を選べる。既定はハイブリッド検索で、選んだ方式の説明を 1 行出す。
- 入力のたびに検索する。深いモードのときだけは、Enter で検索する。
- 拡張子の欄(`pdf,md` のように書く)で、対象の形式を絞れる。
- Enter は、入力が前回から変わっていれば検索し、変わっていなければ選んでいるファイルを開く。
- 結果の行から、開く・ファイルの場所を表示(macOS では Finder、Windows ではエクスプローラー)・パスのコピーができる。選んだ行の抽出済みテキストを横に表示する。
- 画面上部のメニューでワークスペースを切り替えられる。索引の状態の表示と、索引の更新ボタンがある。
- 裏で実行した検索に相当するコマンドと所要時間を、画面の下に出す。

## Raycast 拡張

`raycast/` に、Raycast(macOS のランチャー)から検索する拡張がある。デーモン(`qany serve`)に検索を頼むので、先にデーモンを動かしておく。

```bash
cd raycast
npm install
npm run dev      # Raycast に開発用の拡張として読み込む
```

| コマンド | 内容 |
|---|---|
| Search Files | 検索する。検索方式(ハイブリッド検索、ハイブリッド検索の深いモード、全文検索、意味検索、ファイル名検索)は、検索欄の右のメニューで選び、次回も覚えている |
| Switch Workspace | 既定のワークスペースを選ぶ。Search Files の中からは ⌘⇧W で切り替えられる |

- 結果の右側に、一致した箇所の抜粋、場所、ページや行、サイズ、更新日、方式ごとの順位を出す。
- 操作: Enter で開く、⌘Enter で Finder に表示、⌘O でアプリを選んで開く、⌘⇧C でパスをコピー。
- デーモンが動いていないときは、`qany serve` を実行する案内を出す。
- `daemon.json` の場所を変えている場合は、拡張の設定「Daemon State File」で指定する。

## MCP サーバー(`qany mcp`)

AI エージェントから使う 4 つのツールを提供する。起動したままモデルを保持するので、2 回目以降の意味検索は 0.1 秒前後で返る。

| ツール | 内容 | 引数 |
|---|---|---|
| `search` | 中身の検索。既定はハイブリッド検索 | `query`、`kind`(`hybrid` / `text` / `semantic`)、`deep`、`limit`(1〜50)、`source`、`extensions` |
| `find_files` | ファイル名・フォルダ名の検索 | `query`、`limit`、`source`、`extensions`、`directory` |
| `get` | 抽出済みテキストの取得。長い文書は分けて返す(既定 20,000 文字ずつ。続きは `next_offset` を `offset` に渡す) | `path`、`page` または `line_start` / `line_end`、`offset`、`max_chars` |
| `status` | 登録ディレクトリと索引の状態 | なし |

- モデルが使えないときや埋め込みが未計算のときは、エラーにせず、全文検索の結果に理由(`note`)を付けて返す。
- 使うワークスペースは起動時に決まる。別のワークスペースを使わせたいときは `qany -w work mcp` のように起動する。

```bash
claude mcp add qany -- uv run --project /path/to/qany qany mcp   # Claude Code に登録する例
```

ほかのクライアントでは、コマンドに `uv`、引数に `run --project /path/to/qany qany mcp` を指定する。
このリポジトリを Claude Code で開いた場合は、`.mcp.json` によって `qany` サーバーが使える(初回に許可を求められる)。

## ワークスペース

登録ディレクトリと索引を、用途ごとに分けて管理できる(venv や conda の環境にあたる)。何もしなければ、`default` という 1 つのワークスペースを使う。

```bash
uv run qany workspace create work            # 作る(名前は英小文字、数字、-、_)
uv run qany -w work source add ~/work/docs   # -w で、その 1 回だけ指定する
uv run qany -w work index
uv run qany -w work search 見積もり

uv run qany workspace use work               # 既定にする(どのターミナルでも、GUI や Raycast でも)
uv run qany workspace link work              # このフォルダとその下では work を使う(.qany ファイルを書く)
uv run qany workspace list                   # 一覧と、いま選ばれているもの
uv run qany workspace current                # いま選ばれているものと、その理由
uv run qany workspace rename work job        # 名前を変える
uv run qany workspace remove job             # 索引を消す(文書には触らない。確認を求める。--yes で省略)
```

どのワークスペースを使うかは、`-w`、環境変数 `QANY_WORKSPACE`、カレントディレクトリかその親にある `.qany` ファイル、`qany workspace use` で選んだ既定、`default` の順で決まる。
存在しない名前を指定するとエラーになる。`qany status` と検索結果の末尾に、使っているワークスペースと、それが選ばれた理由を表示する。

conda のようにターミナル単位で切り替えたいときは、`.zshrc`(bash なら `.bashrc`)に次の 1 行を足す。

```bash
eval "$(qany shell-init)"
```

以後、`qany activate work` と `qany deactivate` が使える。

## 設定

設定ファイルは `~/.config/query_any/config.toml`。なくても動く。ワークスペースごとの設定は、そのワークスペースのフォルダの `config.toml` に書くと、全体の設定を項目ごとに上書きする。

```toml
[index]
extra_excludes = ["*.bak", "archive/"]   # 既定の除外に足す(excludes と書くと、既定を置き換える)
include_hidden = false                   # 隠しファイルも索引する
respect_gitignore = true                 # .gitignore で除外されたものを索引しない
max_file_bytes = 52428800                # これより大きいファイルは読まない(既定 50MB)

[chunk]
max_chars = 1200                         # 本文を区切る長さ

[embedding]
provider = "auto"                        # auto / onnx / local(PyTorch) / none(意味検索を使わない)
model = "cl-nagoya/ruri-v3-30m"          # 変えたら qany model convert と qany index を実行する
max_tokens = 1024
batch = 16

[rerank]
provider = "auto"                        # auto / onnx / local / none
model = "cl-nagoya/ruri-v3-reranker-310m"
depth = 10                               # 深いモードで並べ直す件数
max_tokens = 512
batch = 8
```

`provider = "auto"` は、検索には ONNX を、大量の埋め込みを計算する索引作成と再ランキングには PyTorch を使う(それぞれ速いほう)。

### データの置き場所と環境変数

macOS と Linux では次の場所を使う。Windows では、`~/.local/share/query_any` の代わりに `%LOCALAPPDATA%\query_any`、`~/.config/query_any` の代わりに `%APPDATA%\query_any` を使う。

| 場所 | 中身 |
|---|---|
| `~/.local/share/query_any/index.sqlite` | `default` ワークスペースの索引(登録ディレクトリ、全文索引、埋め込み、名前の表) |
| `~/.local/share/query_any/workspaces/<名前>/` | ほかのワークスペースの索引と設定 |
| `~/.local/share/query_any/models/` | ONNX に変換したモデル |
| `~/.local/share/query_any/daemon.json` | デーモンの接続情報 |
| `~/.config/query_any/config.toml` | 全体の設定 |

| 環境変数 | 内容 |
|---|---|
| `QANY_WORKSPACE` | 使うワークスペース |
| `QANY_CONFIG` | 設定ファイルの場所 |
| `QANY_DB` | 索引ファイルを直接指定する(ワークスペースの仕組みを通さない。評価やテスト用) |
| `QANY_DATA_DIR` | `~/.local/share/query_any` の代わりの場所(試験用) |

## 手元の文書で試す

`documents/` は git 管理外のフォルダで、自分の文書を置いて試すために使う。

```bash
mkdir -p documents                                  # 試したい文書をここに置く
uv run qany source add documents --name documents   # 初回だけ
uv run qany index                                   # 文書を足したり変えたりしたら実行する(デーモンが動いていれば自動)
```

## テストと評価

```bash
uv run pytest -q                                       # テスト
uv run python scripts/fetch_dataset.py                 # 評価用の文書を datasets/corpus/ に取得する(約 43MB)
uv run python scripts/eval_queries.py --kind hybrid    # 正解付きクエリ 174 件で、1 位の件数・上位 5 件の件数・MRR を出す
uv run python scripts/eval_queries.py --kind hybrid --deep   # 深いモードで評価する(数分かかる)
uv run python scripts/compare_embeddings.py MODEL ...  # 埋め込みモデルどうしを比べる
```

評価用の文書は、公開ライセンスの 163 件(小説、設計書、仕様書、政府文書。txt / md / pdf / docx / pptx / xlsx / html / epub)。文書そのものはリポジトリに含めず、一覧(`datasets/manifest.toml`)だけを管理する。互いに似た文書を多く含み、一部はファイル名から中身が分からない名前にしてある。
評価用の索引は `datasets/index.sqlite` に作られ、普段使う索引とは別になる。同じ索引を CLI や GUI で試すには、`QANY_DB=datasets/index.sqlite uv run qany gui` のように指定する。

## まだできないこと

- クラウドの AI(埋め込み、再ランキング)への切り替え、検索結果の要約
- 画像の中の文字、スキャンした PDF の検索
- Windows と Linux での動作確認(コードは一部対応しているが、試していない)
- 普段の文書フォルダや、数万ファイルの規模での確認(これまでの確認は、評価用の 163 文書が相手)

## フォルダ構成

- `src/query_any/` — 本体(CLI、デーモン、GUI、MCP サーバー、検索、索引)
- `raycast/` — Raycast 拡張(TypeScript)
- `tests/` — テスト
- `scripts/` — 評価用データの取得と評価のスクリプト
- `datasets/` — 評価用の文書の一覧と、正解付きクエリ
- `docs/` — 設計、既知の問題、今後の候補
- `documents/` — 手元の文書を置いて試す場所(git 管理外)
- `.local/` — ローカル専用のメモ(git 管理外)

## ライセンス

MIT([LICENSE](LICENSE))。既定で使うモデル(`cl-nagoya/ruri-v3-*`)は、このリポジトリには含まれず、`qany model convert` で Hugging Face から取得する。モデルのライセンスは、それぞれのモデルのページを参照。
