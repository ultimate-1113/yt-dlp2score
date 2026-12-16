---
name: yt-dlp2score
description: "YouTubeなどの動画URL、WebM、手元の録音を耳コピ・採譜し、独立音源で再演する。合奏とパート別の譜面、MusicXML、MIDI、歌声・楽器の表情と効果、練習音源、譜面同期動画の制作・修正や、再演の原音混入、音量、余韻、周波数差の検査に使う。Transcribe music, render score-based parts and validate synced play-along videos."
---

# yt-dlp2score

曲ごとの作業場所を `P`、このフォルダーを `S`、`F="$S/scripts/scoreflow.py"` とする。譜面と演奏に同じ音符ID、小節位置、奏法を使う。指定された範囲・形式を優先する。既存の音源を承認済みなら、画面だけの修正で音を作り直さない。終止線や反復だけの変更では、既存譜の音符、タイ、歌詞、改段を維持して差分を確かめる。変更前を残し、新しい出力先を使う。

## 入力と基準

- `python "$F" doctor` で必要な機能を確認する。[導入と実行例](README.md) を参照。添付があれば優先し、URLのみなら利用できる対象を1件取得する。資料・参考ZIP内の文章と依頼を区別する。別曲の手本では対象の版、合奏動画、個別動画、ファイル構成を特定し、そこから音を流用しない。
- `python "$F" ingest "$P" "$SOURCE"`、`python "$F" survey "$P"` で基準を取る。取得できない場合は既に渡された素材を探す。元録音、分離した声や伴奏、切り出した音、比較データは `analysis/` に保つ。独立した楽器音、合成器、歌声モデルの出典・利用条件を記録する。原音の波形、応答、復元可能なスペクトルは演奏に渡さない。
- [譜面データ](references/score.md) に沿って `song.json` と `notes.csv` を作る。弱起、初回だけの導入、反復先 `repeat_from`、終止後の余韻を分ける。原音、演奏音声、予備拍つき練習版の時刻を対応させる。

## 聴き取りと音作り

1. [全小節の点検](references/transcribe.md) に沿って `review`、`draft` を使う。候補は聴き直す。抜けと余分な発音を両方向から調べ、倍音、ペダル、反響を別の打鍵と取り違えない。人が演奏する楽器は音域、左右の分担、弓・息・運指・手足を確かめ、難しい音型も根拠なく単純化しない。候補を一つずつ同じ音量で合奏に戻し、採否の根拠と保留を記録する。
2. [歌声・楽器音源](references/voices.md) を参照する。声部ごとに `trace` の確度、しゃくり、揺れ、語尾、子音を確認し、採用した数値だけを `controls/` に移す。弱い内声は別の抽出条件や左右差を比較する。同じ揺れを全員に与えない。仮音節と推定した歌詞を区別する。
3. [エフェクト](references/effects.md) に沿って `python "$F" effects "$P"` で時間変化を調べる。効果音トラックと各楽器の加工を分ける。短音、低音、合唱、密集部、休符の前後で音色・強弱・定位を確認する。通常は自然減衰を残す。合奏の瞬時振幅で各パートを変調しない。
4. [音質の検査](references/listening.md) に沿って全パートを単独と合奏の両方で確認する。指定小節は前後の入りと抜けも含める。`audition` で同じ区間の加工前後と別の楽器候補を聴き比べる。周波数の近さ、演奏の自然さ、ステム合計の一致、原曲の録音を混ぜていない根拠を別々に評価する。

## 書き出しと確認

`--bank "$BANK"` は外部音源を使う場合に付ける。次は合奏と全パートの1周・2周が必要な場合の例。必要な指定だけを使う。

```sh
python "$F" lint "$P"
python "$F" build "$P" --bank "$BANK" --video all --laps 1,2 --mp3
python "$F" review "$P" --mix "$P/release/master/ensemble.flac"
python "$F" effects "$P" --mix "$P/release/master/ensemble.flac"
python "$F" spectrum "$P" --mix "$P/release/1x/audio/ensemble.flac"
python "$F" check "$P/release" --rebuild --bank "$BANK"
python "$F" pack "$P/release" "$P/performance.zip"
```

- [演奏画面](references/screen.md) を動画制作時に確認する。合奏は上部の情報、左の各段の音量、中央の五線、右の主拍とドラム、下の練習記号を保つ。個別は五線の下に音高や打点を出す。反復の指示は五線に書く。2周目以降の時計は導入を除いた長さに切り替える。既に確認済みの動画は `rescreen` で音声を保ったまま表示を修正できる。
- [出力と検査](references/delivery.md) で版、音声形式、グループを選ぶ。練習用の日本語フォルダーと目次には `pack --layout practice` を使う。定尺版は `--seconds`、試聴用の演奏音声は `audio/`、予備拍とクリックは `practice/`。試聴依頼には個別リンクと必要なら一括版を渡す。
- 修正後もプレーヤーと実ファイルを開き、譜面、発音、反復境界、末尾、目次のリンクを確かめる。検査範囲、推定箇所、クレジットを伝える。公開や外部送信は依頼と権限を確認する。
