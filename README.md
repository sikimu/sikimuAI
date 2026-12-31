# sikimuAI

文章補完と一問一答を同じ文字単位のRNNで試すプロジェクトです。
今回の weights.bin は宮沢賢治『注文の多い料理店』の本文のみで学習しました。
「二人の若い紳士」などを入力して文章補完を試せます。対話用の追加学習は行っていません。

## 同じモデルを作る
[青空文庫 図書カード43754](https://www.aozora.gr.jp/cards/000081/card43754.html) の新字新仮名版。
底本は新潮文庫『注文の多い料理店』、入力は土屋隆、校正はnoriko saito。
train/prepare.py でルビ、書誌情報と行頭の字下げ、空行を除き、漢字交じりの本文5,552文字を抽出しました。
辞書426文字、59,435パラメータ、ファイル239,017バイト。全編を使用し、未学習部分での評価は行っていません。

空の data/ で下記の手順を実行してください。本文と重みは上書きされます。
```sh
python -m pip install numpy==2.3.5
python train/prepare.py
python train/train.py
```

## 学習
UTF-8で data/book.txt に本文を入れます。対話も学習する場合は
data/train.tsv に質問と返答をタブ区切りで1行ずつ追加します。
任意で評価用の holdout.txt と eval.tsv を同じ形式で用意できます。
質問は64文字以内、返答は32文字以内を推奨します。

```sh
python -m pip install numpy==2.3.5
python train/train.py
```

Python 3.12で確認。毎回seed 42で初期化し、学習データからNFCの文字辞書を作成します。
隠れ64のtanh RNNで本文を140回更新し、対話データがある場合は本文と問答の損失を
3対7で混ぜて200回更新します。出力はルートの weights.bin に上書きします。
量子化は行わず、文字辞書と設定を含むJSONとfloat32の重みを保存します。
本文はGitの追跡対象外です。配信用の重みは追跡します。

## 試す
index.html を開いて生成した weights.bin を選択するか、
このディレクトリで python -m http.server 8000 --bind 127.0.0.1 を実行し
http://127.0.0.1:8000/ を開きます。推論はブラウザー内で行います。

文章補完は文末の候補をTabで確定、Escで破棄できます。対話は履歴を保持しません。
入力可能な文字は学習データに依存します。

## 一人語り
声は標準の少女（やわらか）だけを使用します。最初のひとこと（128文字以内）を読み終えたら、文章補完と同じモデルで最大20文字を生成します。
次の入力は今読み終えた断片だけです。読み上げ用のかな変換はモデルへの入力に影響しません。
停止、Esc、モード変更、ページ離脱で終了します。文字の選択は確率的です。

[hitokoe](https://github.com/fixtan/hitokoe/tree/069115098eede253795b7ba4fc8d2e418cacc6ba) のフォルマント合成を使用。
MITライセンスは [voice/LICENSE](voice/LICENSE) に収録。録音や外部音声サービスは不要です。
初回の開始時だけ voice/voice.js を読み、Web Audioで波形を再生します。
作品用の簡易読み辞書なので、漢字や助詞は誤読することがあります。
別の作品に替えるときは voice/main.js の読みも更新してください。

再ビルドするには voice ディレクトリで以下を実行します。通常の利用には不要です。
```sh
curl -fLO https://raw.githubusercontent.com/fixtan/hitokoe/069115098eede253795b7ba4fc8d2e418cacc6ba/hitokoe.js
sed '/^export const PEOPLE = {/,/^};/d; /^export const person =/c\export const person = () => ({ ...BASE });' hitokoe.js > single.js
npx --yes esbuild@0.25.12 main.js --charset=utf8 --bundle --minify --outfile=voice.js --banner:js='/*! hitokoe MIT (c) 2026 Lain (fixtan), see LICENSE */'
```
