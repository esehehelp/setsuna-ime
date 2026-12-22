# Setsuna IME

CPU だけで 1 文あたり約 1 ms で変換できる、非自己回帰ニューラルかな漢字変換（CTC-NAT）ベースの日本語入力メソッド（IME）です。
研究・開発段階のプロジェクトですが、公開しているモデル（Apache-2.0）と辞書（CC BY-SA 4.0）はインストーラーから自動で取得でき、そのまま試せます。

| プラットフォーム | フロントエンド | 対応環境 | ステータス |
|---|---|---|---|
| **Windows** | TSF | Windows 10 / 11（x64） | 利用可能 |
| **Linux** | fcitx5 | x86_64・fcitx5 5.1.12 以上・glibc 2.39 以上 | 利用可能 |
| **Android** | Android IME | arm64・Android 8（API 26）以降 | 開発中 |

## どんな IME か

外部ランタイムを使わず、Rust 製の独自推論エンジンで CPU のみでリアルタイムに変換します。変換モデル・読み補正モデル・形態素解析器・任意のローカル英訳モデルまで外部ランタイムなしで動作します。x86_64（AVX-512 VNNI / AVX-VNNI / AVX2 / AVX）や arm64（NEON / dotprod）の SIMD に最適化し、モデル重みのメモリマップ読み込みや学習・予測履歴の遅延読み込みによって省メモリと高速な起動を両立しています（Windows ではログインごとに 1 つの共有エンジンをアプリ間で共有します）。

- **ライブ変換と文節編集**: 入力しながらリアルタイムに変換結果を表示します。入力途中の末尾の語はキーごとにちらつかないようかなのまま保持し、少し手を止めると自動で変換されます（保留時間は設定画面で 0〜500 ms に調整でき、`Space` や `Enter` で待たずに変換・確定できます）。カーソル直前の文の読みを形態素解析して一緒に変換する文脈考慮変換、読み辞書による崩れた先頭候補の差し替え、表示されている文字をそのまま 1 文字ずつ消せる Backspace（漢字列も読み辞書で語単位に分割）、`Esc` 1 回でかなに戻し 2 回目で取り消す操作、文節の移動・伸縮（括弧や `/` `%` `&` などの記号位置での文節区切り、記号前後の漢数字の自動算用数字変換にも対応）、選択した文節だけの字種変換（`F6`〜`F10`）、変換中にそのまま次の文字を打って確定する操作、未確定文字を保持したままの入力モード切替（ひらがな／カタカナ／半角カタカナ／全角英数／半角英数）、`Space` で末尾の文節だけを変換するモード（設定で切替）に対応しています。
- **紛らわしい箇所の検出と `Tab` 修正**: 入力の手を止めると、対立候補との差が小さい文節や読み補正・形態素解析と食い違った文節（たとえば「記者」と「汽車」のような同音異義語）に印が付きます（Windows は波線、fcitx5 は太字、Android は自動修正スパン）。`Tab`（末尾からは `Shift+Tab`）を押すとその文節へ飛んで有力な別候補を選んだ状態で一覧が開くので、読み返して直す手間を減らせます。
- **英日混在と誤入力補正**: 日本語入力のまま英単語・URL・メールアドレス・ファイルパス・CLI フラグ（`--foo`）・`@` メンションを自動で判別してそのまま残します。`github` → `GitHub`、`pc` → `PC`、`rust/go` → `Rust/Go` のような固有名詞・略語の大文字化や、英文の文頭大文字化にも対応します。打ち間違いについても、ニューラル読み補正モデル（しきい値は設定画面で調整可能）とルールベースの補正（隣接キー・余分なキー・文字入れ替え、`ず`/`づ` の取り違え、Shift の離し遅れなど）を組み合わせています。
- **配列と便利変換**: 標準ローマ字（`zh` / `zj` / `zk` / `zl` での矢印入力にも対応）のほか、AZIK・Simplified-AZIK・新月配列・せおと配列・せおと配列 Plus・JIS かな入力、Mozc 形式のカスタムローマ字表に対応します。日付や時刻（`きょう`、`らいしゅうのすいようび`、`ようび`、`30ぷんまえ`）、数字・和暦・簡単な計算（`1+2=`）・文字コード（`U+3042`）、絵文字・顔文字・記号変換、AI ツール向けの `/コマンド`・`$スキル`・`@ファイル` 透過（設定でオン）も使えます。
- **学習・予測・辞書**: 選んだ候補は文単位・単語単位・文節編集時のいずれも学習されてアプリ間で共有されます。変換中の `Ctrl+Delete` で学習取り消しや候補の非表示化、予測表示中の `Ctrl+Delete` で予測履歴からの削除もできます。入力中に `↓` を押すと確定履歴から予測候補が出ます（入力中に勝手にポップアップは出しません）。ユーザー辞書は Google 日本語入力 / Mozc 互換形式で、Mozc・MS-IME・ATOK・Gboard からのインポートに対応しています。
- **カスタマイズ機能**: 共通の設定画面（デスクトップでは `setsuna-settings`、Android ではアプリ内）から変換挙動・記号の全角半角・ユーザー辞書・学習・アプリごとのオン／オフや機能切替を行えます。「詳細設定」ページでは、各機能やモデル（英日混在・英訳・形態素解析器・読み補正・文脈考慮変換など）のオン／オフ、候補 1 ページの件数、ライブ変換の開始文字数や各種待ち時間、解析器／英訳モデルのアイドル解放時間、入力文字の診断ログ記録まで細かく調整できます。デスクトップ版ではさらに、候補ウィンドウの外観調整（Windows）・オン／オフ切替キーや英訳キーの変更・外部 TSV 辞書（自動再読み込み・前方一致予測対応）・辞書検索・候補の右クリック先頭固定（Windows）も用意しています。また、`こまんど` と単独で打って変換すると、ライブ変換・紛らわしい箇所の下線・予測変換をその場で切り替えられます。
- **ローカル英訳（任意・翻訳モデル別途配置）**: 公開している翻訳モデル [Ginnan-v1.0-medium](https://huggingface.co/esehe/Ginnan-v1.0-medium)（Apache-2.0、約 155 MB、0.3.2 より後のエンジンが必要）を配置すると（`[engine] translator_manifest`、Windows では `install.ps1 -Translator`、Android では `push-models.ps1 -Translator`）、入力・変換中の文を `F11`（Android は候補バーの英訳ボタン）でオフライン CPU 推論により英訳してそのまま確定できます（文単位分割・ビーム探索対応、デスクトップでは入力停止後に先読み英訳）。
- **LLM による書き直し（任意・Windows / Linux）**: OpenAI（Sign in with ChatGPT / API キー）または OpenAI 互換 API を使い、変換時に自然な日本語へ整えた候補を先頭に出せます（有効時は入力モード表示が `直` になります）。パスワード欄や、URL・メール・パス・API キー・長い数字・機密語を含む文脈は送信しません。

## インストール

### Windows（TSF）

PowerShell 5.1 または PowerShell 7（`pwsh`）で以下を実行します。IME 登録時に UAC ダイアログが出ます。

```powershell
irm https://github.com/esehehelp/setsuna-ime/releases/latest/download/setup.ps1 | iex
```

モデルを `Diphylleia-v1.0-flash` に変えたい場合や、辞書なしで試したい場合はオプションを付けます。

```powershell
# モデルを変更
& ([scriptblock]::Create((irm https://github.com/esehehelp/setsuna-ime/releases/latest/download/setup.ps1))) -Model Diphylleia-v1.0-flash

# 読み辞書・形態素解析器なしで導入
& ([scriptblock]::Create((irm https://github.com/esehehelp/setsuna-ime/releases/latest/download/setup.ps1))) -NoDictionaries
```

- リリース zip を展開して `install.cmd` を実行する手動導入もできます（Visual C++ ランタイム 14.44 以上がない場合は自動で入ります）。
- 設定画面はタスクバーの入力モードアイコン（「あ / A / 直」など）を右クリック →「設定...」から開けます。
- 更新時はシムが本体 DLL を差し替え旧エンジンも切り替えるため、起動中のアプリを再起動せずに反映されます。導入済みコンポーネントのパスは `%ProgramFiles%\setsuna-ime\installed.toml` で管理され（`config.toml` は書き換えません）、管理者権限アプリでも安全に動作します。
- アンインストールは Windows の「設定 → アプリ（Setsuna Japanese IME）」または `%ProgramFiles%\setsuna-ime\uninstall.ps1` から行えます。

### Linux（fcitx5）

x86_64 で、次のバージョン以上のライブラリがある環境向けです（検証は Arch Linux で行っています）。

- fcitx5 5.1.12
- glibc 2.39
- libstdc++ 6.0.32（GCC 13.2）
- WebKitGTK 4.1（設定画面を使う場合）

fcitx5 が古いとインストールは完了しますが、アドオンが読み込まれません。バージョンは `fcitx5 --version` で確認できます。

既定モデルと辞書を取得し、fcitx5 への登録・再起動まで行います。

```sh
curl -fsSL https://github.com/esehehelp/setsuna-ime/releases/latest/download/install.sh | sudo bash
```

```sh
# モデルを変更
curl -fsSL https://github.com/esehehelp/setsuna-ime/releases/latest/download/install.sh | sudo bash -s -- --model Diphylleia-v1.0-flash

# 辞書なし／fcitx5 への自動登録をしない場合（読み補正モデルなしは --no-corrector）
curl -fsSL https://github.com/esehehelp/setsuna-ime/releases/latest/download/install.sh | sudo bash -s -- --no-dictionaries --no-register
```

- fcitx5 用の候補パネルテーマ（`setsuna` / `setsuna-dark`）も同梱されます。
- 設定画面は fcitx5 の設定画面・ステータスメニュー・アプリメニューの「Setsuna の設定」から開けます（WebKitGTK 4.1 が必要です）。
- アンインストールは `sudo /usr/lib/setsuna-ime/uninstall.sh` を実行します。

### Android（開発中）

日本語 QWERTY キーボード（数字行付き）、フリック記号付き数字パッド、テキスト編集パネル、クリップボード履歴、候補バーの英訳ボタン（翻訳モデル配置時）を備えています。

1. リリース版の `setsuna-ime-<version>-android-arm64.apk`（現在はデバッグ鍵で署名）をインストールします。
2. アプリを開き、「セットアップ」画面から変換モデル（読み補正モデルを含む）と辞書（読み辞書・形態素解析器）をダウンロードします。
3. 同じ画面の「入力方法の設定」で Setsuna を有効化し、「切り替え」からキーボードを選びます。

## 基本操作

| 操作 | キー（既定） |
|---|---|
| IME オン／オフ | `半角/全角`、`Alt+半角/全角`、`` Alt+` ``、`` ` ``（Linux のみ）、`IME オン` / `IME オフ`（Windows のみ） |
| 入力モード切替 | `カタカナ/ひらがな`、`無変換`、`英数` など（未確定文字を保持したまま切替） |
| 全角スペース（未変換時） | `Shift+Space` |
| 変換・候補選択 | `Space` / `↓` / `↑` / `PageUp` / `PageDown` / 数字キー |
| 文節の移動・伸縮 | `←` / `→`（移動）、`Shift+←` / `Shift+→`（伸縮） |
| 字種変換（全体／選択文節） | `F6` ひらがな、`F7` カタカナ、`F8` 半角カタカナ、`F9` 全角英数、`F10` 半角英数（`Ctrl+U/I/O/P/T` でも可） |
| 英訳（翻訳モデル配置時） | `F11`（詳細設定で変更可、Android は候補バーの英訳ボタン） |
| かなに戻す／キャンセル | `Esc`（1 回目でかなに戻し、2 回目で取り消し） |
| 紛らわしい箇所の修正（ライブ変換中） | `Tab`（最初の箇所へ移り有力な別候補を選択、続けて押すと次の候補）、`Shift+Tab`（最後の箇所から） |
| 予測候補を開く | 入力中に `↓` |
| 学習取り消し／候補の非表示／予測削除 | 変換中または予測表示中に `Ctrl+Delete` |
| 候補を先頭に固定／解除（Windows） | 候補ウィンドウで右クリック |

オン／オフの切替キーや英訳キーは設定画面または `config.toml` から変更できます。設定ファイルは Windows では `%APPDATA%\setsuna-ime\config.toml`、Linux では `~/.config/setsuna-ime/config.toml` に置かれます。診断ログ（Windows: `%APPDATA%\setsuna-ime\tsf.log`、Linux: `~/.local/state/setsuna-ime/fcitx5.log`、4 MB ごとにローテーション）には既定で入力文字や変換結果を残さず、文字数のみを記録します（調査時に記録が必要な場合のみ、設定画面の「詳細設定」または `config.toml` の `[diagnostics]` で `log_typed_text = true` を設定してください）。

## 公開モデルとベンチマーク

配布しているモデルと辞書はすべて [crates/tsf/models.json](crates/tsf/models.json) に Hugging Face のリビジョンと SHA-256 を固定しており、ログイン不要で検証付きダウンロードされます。検証済みのファイルが手元にあればオフラインでも再利用します。

### 変換モデル（Apache-2.0）

| モデル | サイズ | 1 位一致<br>（`wiki_fresh_v4` / `AJIMEE` / `probe_v6`） | 上位 5 位一致<br>（`wiki_fresh_v4` / `AJIMEE` / `probe_v6`） | 速度<br>（中央値） | 特徴 |
|---|---:|---:|---:|---:|---|
| [Cymbidium-v1.3-xsmall](https://huggingface.co/esehe/Cymbidium-v1.3-xsmall)（既定） | 約 15 MB | 82.6% / 80.7% / 84.5% | 89.0% / 89.6% / 90.0% | 1.3 ms | 小型・高速の標準モデル |
| 　＋ リランカー（Windows の既定） | 約 38 MB | 83.6% / 82.0% / 85.4% | 89.2% / 89.8% / 90.0% | 3.3 ms | 上位候補を並べ直して 1 位の精度を上げる |
| [Diphylleia-v1.1-flash](https://huggingface.co/esehe/Diphylleia-v1.1-flash) | 約 17 MB | 85.0% / 80.6% / 86.1% | 93.5% / 94.3% / 93.2% | 2.9 ms | 浅い自己回帰デコーダー付き、1 位・上位 5 候補とも高精度 |
| 　＋ リランカー | 約 40 MB | 85.7% / 81.2% / 86.4% | 93.6% / 94.6% / 93.5% | 7.6 ms | 最も高精度 |
| [Cymbidium-v1.2-xsmall](https://huggingface.co/esehe/Cymbidium-v1.2-xsmall)（0.3.2 の既定） | 約 23 MB | 83.2% / 79.5% / 84.8% | 89.0% / 88.5% / 88.7% | 1.0 ms | 以前の標準モデル |
| [Diphylleia-v1.0-flash](https://huggingface.co/esehe/Diphylleia-v1.0-flash) | 約 25 MB | 83.1% / 77.7% / 85.8% | 92.9% / 92.7% / 93.5% | 3.7 ms | v1.1 の前の版 |
| *参考: [zenz-v3.2-small](https://huggingface.co/Miwa-Keita/zenz-v3.2-small-gguf)（Q5_K_M）* | — | *74.0% / 76.6% / 81.6%* | *78.6% / 83.9% / 86.7%* | *約 990 ms* | *他IMEでよく使われるモデル* |

評価は [2026-11-12 時点の標準評価セット](https://huggingface.co/datasets/esehe/setsuna-ime-eval)（`wiki_fresh_v4` 4,998 件 / `AJIMEE` 628 件 / `probe_v6` 309 件）を使い、変換エンジン単体（ビーム幅 20、`Cymbidium-v1.3-xsmall` は 16、Diphylleia はデコーダー探索打ち切り幅 8、読み補正モデルなし）で計測した一致率です（全角・半角の違いは無視）。実際の IME ではこれに読み辞書による補完が加わります。速度は `AJIMEE` 628 件を変換したときの中央値です（参考の `zenz-v3.2-small` は 200 文を llama.cpp で 1 スレッド・ビーム幅 5・直前文脈 40 文字の条件で計測）。

`Cymbidium-v1.3-xsmall`・`Diphylleia-v1.1-flash`・リランカーは 0.3.2 より後のエンジンが必要です。0.3.2 の `setup.ps1` / `install.sh` で選べるのは `Cymbidium-v1.2-xsmall` と `Diphylleia-v1.0-flash` です。

### 付属コンポーネント

標準インストール時に変換モデルと一緒に自動で入ります。

| コンポーネント | 配布物 | ライセンス | サイズ | 役割 |
|---|---|---|---:|---|
| 読み補正モデル | [Nandina-v1.0-tiny](https://huggingface.co/esehe/Nandina-v1.0-tiny) | Apache-2.0 | 約 4 MB | 打ち間違いを含む読みを変換前に補正（しきい値は設定で調整可） |
| リランカー（Windows のみ） | [Primula-v1.1-small](https://huggingface.co/esehe/Primula-v1.1-small) | Apache-2.0 | 約 23 MB | 差の小さい上位候補を文脈から採点し直して並べ替え（`install.ps1 -NoReranker` で省略） |
| 読み辞書 | `lexicon-v6.lexicon`（[setsuna-ime-dict](https://huggingface.co/esehe/setsuna-ime-dict)） | CC BY-SA 4.0 | 約 27 MB | 誤変換の除外、崩れた先頭候補の差し替え、2 位以下の並べ替え、同音語・複合語・単漢字の補完、漢字列の区切り判定 |
| 形態素解析器 | `nid-ma-v2-600k-tb-packed`（[setsuna-ime-dict](https://huggingface.co/esehe/setsuna-ime-dict)） | CC BY-SA 4.0 | 約 7 MB | 文節区切り・読み照合（ライブ変換の末尾保留・紛らわしい箇所の検出・文節編集・前の文ごとの変換） |

## ソースからのビルド

Rust（stable）があれば、モデルファイル未配置でも `cargo build --release` と `cargo test` を実行できます。

- **Windows**: `cargo build --release` のあと `pwsh crates/tsf/install.ps1` で公開モデル・辞書を取得して導入できます（リリース zip・`setup.ps1` の作成は `pwsh crates/tsf/package.ps1`）。
- **Linux（fcitx5）**: fcitx5 開発パッケージ（5.1.12 以上）・WebKitGTK 4.1 開発パッケージ・C/C++ コンパイラ・`cmake`・`curl`・`jq` を用意し、`crates/linux/package.sh` を実行したあと `sudo bash target/dist/install.sh --archive target/dist/setsuna-ime-*.tar.gz` で導入できます。
- **Android**: Android SDK（platform 35 + NDK）・JDK 17+・`rustup target add aarch64-linux-android`・`cargo install cargo-ndk` を用意し、`pwsh crates/android/build.ps1 -Install` でビルド・インストールできます（リリースビルドは `-Release`）。

## ライセンス

- **Setsuna IME 本体**: MIT License（[LICENSE](LICENSE)）。`crates/tsf` の一部は karukan-tsf（MIT）を基にしています（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
- **外部コンポーネント**:
  - [vibrato](https://github.com/daac-tools/vibrato)（MIT / Apache-2.0、`crates/vibrato-packed` に辞書レイアウト変更等を加えて同梱。詳細は [crates/vibrato-packed/VENDORED.md](crates/vibrato-packed/VENDORED.md)）
  - 英日混在入力モデル（[crates/ime-core/data/mixed/README.md](crates/ime-core/data/mixed/README.md)）: FineWeb2-edu-japanese / FineWeb 由来、ODC-By 1.0
  - その他の Rust クレート・辞書データ・配列プリセットの帰属は `Cargo.lock` および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
- **公開モデル・辞書**: 変換モデル（Cymbidium / Diphylleia）、翻訳モデル（Ginnan）、読み補正モデル（Nandina）およびリランカー（Primula）は Apache-2.0、配布辞書（[esehe/setsuna-ime-dict](https://huggingface.co/esehe/setsuna-ime-dict)）は CC BY-SA 4.0 です。モデルの重みおよび辞書ファイル本体はこのリポジトリに含まれません。
