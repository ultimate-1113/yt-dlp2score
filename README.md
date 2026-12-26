# yt-dlp2score

与えられた音源の調査から、新しい演奏、印刷譜、パート動画と検査までの Codex スキル。特定曲の旧版に依存しない。作業者が全小節を聴き、採譜と音作りを判断する。自動推定には音の重なり、弱起、倍音と残響、歌詞で誤りが生じる。

## 導入

1. ZIPを展開する。`yt-dlp2score/SKILL.md` が直下にあるフォルダーを1個単位で扱う。
2. 個人用は既に認識されている `~/.codex/skills/yt-dlp2score/` または `~/.agents/skills/yt-dlp2score/` の一方、リポジトリ用は `.agents/skills/yt-dlp2score/` に置く。すでに同名のフォルダーがあれば差分を確認する。環境によっては新規セッションの開始後に認識される。
3. Codex では `$yt-dlp2score この録音を全パートで採譜し、独立した音源で合奏と練習動画を作って` のように呼び出す。登録しなくても以下のコマンドは単独で使える。

Python 3.11 以降、Cairo、libsndfile、FFmpeg と ffprobe を使用。動画では libx264 と AAC、日本語表示には Noto Serif CJK JP、Noto Sans CJK JP と DejaVu Sans を用意する。環境によっては `Y2S_FONT` に日本語フォントのパスを指定する。SoundFont には libfluidsynth、歌声には `onnxruntime` が別途必要。取得済みのファイルだけを調査する場合、yt-dlp の通信は発生しない。

```sh
# 展開したスキルの直下から実行する例。環境と出力を別の作業場所に置く。
S="$PWD"
W="$(mktemp -d)"
python3 -m venv "$W/venv"
. "$W/venv/bin/activate"
python -m pip install -r "$S/requirements.txt"
python "$S/scripts/scoreflow.py" doctor
python -m unittest discover -s "$S/tests" -v
python "$S/scripts/scoreflow.py" build "$S/examples/mini" --out "$W/study" --video all --laps 1,2 --width 960 --fps 24 --mp3
python "$S/scripts/scoreflow.py" parts "$W/study" --laps 2 --out "$W/parts"
python "$S/scripts/scoreflow.py" check "$W/study" --rebuild
python "$S/scripts/scoreflow.py" pack "$W/study" "$W/study.zip"
python "$S/scripts/scoreflow.py" pack "$W/study" "$W/practice.zip" --layout practice
# Node.js がある場合に再生位置の状態遷移も検査する
node "$S/tests/player.mjs" "$W/study"
```

`study/index.html` を開く。自主制作の練習曲 North Window は40音、4小節、3パート。弱起、3連符、和音、タイ、ペダル、テンポ変更、変拍子、休符のクリックと先読みを試せる。外部モデルもインターネット接続も使わずに演奏を作る。曲や外部音源を再配布する場合は各権利者と利用条件の確認が必要。

## 内容

| ファイル | 用途 |
| --- | --- |
| `SKILL.md` | 最終編成から逆算した運用手順 |
| `scripts/scoreflow.py` | CLI。各コマンド末尾の `--help` で引数を表示 |
| `references/score.md` | 譜面、拍子、弱起、ペダル、強弱、数値制御の仕様 |
| `references/transcribe.md` | 取得、反復検出、声部分析、小節別比較 |
| `references/effects.md` | エフェクト検出、再演と差が続く区間、変化量の照合、楽器別の設定 |
| `references/voices.md` | 独立音源、モデル利用、歌詞の推定 |
| [音質の検査](references/listening.md) | 原曲からの試聴、両方向の振幅差、モノ合成、A/B、別プロセスでの再生成 |
| [分奏の点検](references/parts.md) | 全小節の担当と実音の照合、合奏を保つ分担変更と検算 |
| [演奏画面](references/screen.md) | 音量計、先読み、反復、縦横の配置、音声を保った画面変更 |
| [出力と検査](references/delivery.md) | 標準版と日本語の練習用ZIP、シークと検証、既知の制約 |
| `examples/mini` | 曲の入力例。外部音源は不要 |
| `tests` | オフラインの回帰テスト |

このパッケージには録音、分離ステム、学習済みモデル、楽器ライブラリ、既存楽曲の演奏ファイルは含まれない。

## ライセンス

このリポジトリのスキル本体、コード、ドキュメント、テスト、自作デモ「North Window」は [MIT License](LICENSE) で公開します。別途導入する依存ツール・楽器音源・歌声モデルや、利用者が入力する楽曲・録音には、それぞれの利用条件が適用されます。元の録音や外部素材は同梱していません。
