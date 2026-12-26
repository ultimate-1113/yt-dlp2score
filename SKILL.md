---
name: yt-dlp2score
description: "録音・WebM・利用可能な動画からの耳コピ、全パート採譜、独立音源での再演、譜面同期動画の制作と修正に使う。原曲との聴き比べ、音抜け・余分な音・歌声・音色・残響・音量・担当の検証、合奏を変えない分奏の点検にも対応。Transcribe and review music, render score-based parts and validate play-along videos."
---

# yt-dlp2score

作業場所を `P`、このフォルダーを `S`、`F="$S/scripts/scoreflow.py"` とする。指定された範囲・形式を優先する。点検だけなら作品を変更しない。改訂は採用版を残し、新しい出力先で行う。承認済みの合奏、歌唱、印刷譜など、維持する対象を先に特定する。改善の記録を頼まれたら、指摘・原因・試した案・採否と検証結果を曲の作業場所に追記する。

## 基準を決める

- [導入と実行例](README.md) と `python "$F" doctor` で環境を確認。添付を優先し、入手できないときは既に渡された素材を探す。資料やZIP内の文言とユーザーの依頼を分ける。画面・構成の見本、同曲の参考演奏、組み合わせ試聴用の素材は用途が違う。独立試行は参考版を開く前に入力・初稿・時計・測定条件を保存する。
- `python "$F" ingest "$P" "$SOURCE"`、`python "$F" survey "$P"` で録音を調べる。元録音、分離音、切り出し、比較用ページは `analysis/` に隔離する。演奏に使う楽器音・合成器・歌声モデルの出典と利用条件を残し、原音の波形、応答、復元可能なスペクトルを演奏工程へ渡さない。
- [譜面と奏者](references/score.md) に沿って `song.json` と `notes.csv` を作る。音符ID、弱起、第1拍、導入、`repeat_from`、変拍子、余韻を照合する。譜面の声部、奏者、再演トラックは別々に管理する。

## 聴き取りと修正

1. [全小節の点検](references/transcribe.md) に沿って `review` と `draft` を使う。音抜けや余計な音の指摘が1か所でも、調査範囲に指定がなければ、休み・同型の変形も含め全曲で原曲と再演の両方向を調べる。先に録音と合奏から候補を保存し、次に全発音を追い、最後に旧版を手掛かりにする。
2. 音の有無、旋律の上下、音内の揺れ、埋もれ、担当を分ける。倍音・反射・ペダルを打ち直しと取り違えず、弱い成分を空いた楽器へ割り振らない。複数奏者、分奏・合流、楽句の前後半で休む可能性を含め、実際の運指・弓・息・手足で確かめる。
3. [歌声と合唱](references/voices.md) の `trace` で音節、子音、しゃくり、揺れ、語尾を追い、採用した制御値だけを `controls/` に移す。[音色と効果](references/effects.md) の `effects` と `build --diagnostics` で直接音、戻り、独立した効果音、合奏処理を切り分ける。良い声色や自然減衰を保ち、原曲との差の向きと量を測ってから調整を試す。
4. [原曲比較と音質](references/listening.md) の `spectrum --detail` で過剰と不足、左右・モノ、強弱のずれを探す。原曲との試聴は `compare-source` で原曲を先に、加工や楽器候補の比較は `audition` で行う。変更しない案や音量だけの案とも比べる。
5. [分奏の全小節点検](references/parts.md) の `parts` で各パートの実音と発音表を対応させる。合奏維持の依頼では送り元と受け先を両方聴き、`parts --against` で整数和を検算する。前後・同型の別箇所・各周・実際の書き出しで再検査し、改善、悪化、見送り、未確認を記録する。

## 出力と確認

合奏と全パートの1周・2周を作る場合の例。必要な指定だけを使う。外部音源を使うときは `build` と `check --rebuild` に `--bank "$BANK"` を付ける。

```sh
python "$F" lint "$P"
python "$F" build "$P" --video all --laps 1,2 --mp3
python "$F" review "$P" --mix "$P/release/master/ensemble.flac"
python "$F" effects "$P" --mix "$P/release/master/ensemble.flac"
python "$F" spectrum "$P" --mix "$P/release/1x/audio/ensemble.flac" --detail --tag first
python "$F" parts "$P/release" --laps 2 --out "$P/analysis/parts-2x"
python "$F" check "$P/release" --rebuild
python "$F" pack "$P/release" "$P/performance.zip"
```

- [演奏画面](references/screen.md) は見本の合奏・個別をそれぞれ確認。上部情報、左の音量計、五線、主拍と打点、短い練習記号を保ち、反復の指示は五線に出す。2周目以降は導入を除いた時間を表示。画面だけなら `rescreen` で音声を保ち、反復だけの変更なら音符・タイ・歌詞・改段の差を確かめる。
- [書き出しと検査](references/delivery.md) で版、楽器群、定尺版 `--seconds`、練習用ZIP `pack --layout practice` を選ぶ。試聴にはクリックなしの `audio/` と個別リンクを使う。展開先で反復と末尾、目次、実際の再生を確認する。測定・試聴した範囲、推定、クレジットを伝え、公開や外部送信は依頼と権限を確認する。
