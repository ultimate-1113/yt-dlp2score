# 音源を選び、歌を調声する

## 独立した音源バンク

原音の解析場所とは別のディレクトリを作り、`bank.json` と手元の素材を配置する。外部アセットはスキルに含めない。使用前に出典、配布条項、制作目的、商用利用とクレジットの要件を確認する。素材入手元の例は [VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE) と [CHiAKi DiffSinger](https://huggingface.co/chiakic/chiaki-diffsinger)。互換性と利用条件はバージョンごとに調べる。

```json
{
  "strings": {
    "type": "sample",
    "credit": "VSCO 2 Community Edition / Sam Gossner & Simon Dalzell",
    "license": "CC0 1.0",
    "samples": [
      {"file":"violin/G4-soft.flac","midi":67,"lo":1,"hi":72,"attack":0.020},
      {"file":"violin/G4-loud.flac","midi":67,"lo":73,"hi":127,"attack":0.010},
      {"file":"violin/G4-pizz.flac","midi":67,"art":"pizz","release":0.026}
    ]
  },
  "general": {
    "type":"sf2","file":"banks/bank.sf2",
    "credit":"記載が必要な音源名・制作者名","license":"実物の利用条件を転記"
  },
  "singer": {
    "type":"chiaki","file":"Chiaki",
    "credit":"CHiAKi v1.8.1 / Chiaki.C","license":"https://chiaki.ch/character/chiaki#chiaki-terms"
  }
}
```

`song.json` の各トラックに `"kind":"sample","bank":"strings"` のように対応させる。ファイル名は例。パスはこのバンクの内側を参照する。サンプルには単独の楽器として録音・配布された音を選び、実音、奏法、強弱、アタック、ループ端点を確認する。`midi` は元サンプルの実音。`tune_cents` は追加のピッチ補正、`trim` は先頭で捨てるフレーム数、`loop:[a,b]` は元サンプルのループ入力・終端フレーム、`attack/release` は秒。音が短すぎる場合はロングトーン素材や整合するループ点を使う。キットはGM番号完全一致で指定する。

SoundFont は `"kind":"sf2","bank":"general","program":73` などで使う。`program` は0始まり、`preset_bank` は通常0、打楽器は128。Fluidsynth の内蔵エフェクトはオフにして他パートと同じ設定で空間処理する。現在のSF2アダプターは音符個別のピッチ曲線を受けない。素材の権利と録音元の独立性は目視で確認する。音色の出自は波形のチェックサムだけでは保証できない。

同じ音程・強弱範囲・奏法の素材が複数あるときは順番に切り替える。リピートで同じ音符IDには同じテイクを使う。移調時は高域の折り返しを抑えてから演奏速度を補間する。別の収録キーや奏法の比較は `sources.json` のキー、半音差、調律値、ハッシュを照合する。弦の摩擦音や管の息、声の発音を一律のノイズ処理で消さない。

## 歌声の指示

```sh
python -m pip install onnxruntime
python "$S/scripts/scoreflow.py" trace "$P" lead --stem vocal
python "$S/scripts/scoreflow.py" trace "$P" lower --stem vocal
```

`trace` は書いた音の近傍±160セントで倍音を探索する。下声の奇数倍音が見えない場合は信頼度を落とす。音符の始点を0とする10 ms刻みの `id,offset_s,cents,db,confidence` が `analysis/trace-<track>.csv` に出る。`quality-<track>.csv` の `check_pitch=1` は自動推定に採用できる点が半分未満の音。弱い区間では書かれた音高に近づく。上声と下声が1オクターブ違いだと、上声の基音と下声の倍音は重なる。センター・左右差・別の抽出結果を比較し、同じ曲線を2声に使い回さない。

1. しゃくり、滑音、発音の立ち上がり、ビブラート、母音を伸ばすときの揺れ、終わりの抜き方を音符ごとに確認する。伴奏の瞬間的な漏れは値から除く。
2. 確認した数値だけを `controls/lead.csv` などに保存する。列は `id,offset_s,cents,db` が必須。可聴音を数値配列に変えて埋め込まない。曲線は譜面の音符内に指定する。別々の音節に同じ周期・深さの揺れを機械的に足さない。
3. `scripts/chiaki.py` は CHiAKi DiffSinger v1.8.1 の配布時の構成に対応する。`files/acoustic.onnx`、`files/variance.onnx`、`files/linguistic-variance.onnx`、`files/phonemes*.json`、`files/languages.json`、話者埋め込み、`dsvocoder/chiaki_vocoder_2026.12.1.onnx` がある配布ディレクトリを指定する。非互換バージョンは入出力名・フレーム周期・語彙表・契約を確認して別アダプターを作る。重みの名前の置き換えで済ませない。
4. 歌手トラックの例は `{"id":"lead","kind":"chiaki","name":"上声","bank":"singer","lang":"ja","shift":2,"steps":20,"db":-4,"room":0.12}`。`lang` は歌手別に決める。`shift` は内部で下げてから戻す半音数、`steps` は推論ステップ数。必要なら `air, force, sex, rate, depth` をモデルに合わせる。発音の間に空白を置いて `s:1 o:5` と書くと子音と母音に1対5で時間を割り当てる。1発音は12 ms以上。各記号は歌手の語彙で確認する。`lyric` は譜面の文字だけを決める。
5. 調声の前後で狙ったピッチを再検査する。合成テイクの前後を `preutter_ms`（既定22、0〜180）と `postutter_ms`（既定55、0〜250）で残し、語頭の子音と最後の息を確認する。モデルの発音の余白であり、録音から採った音は使わない。追加の摩擦音と重ねる前に、音素配分、前後の無音、子音の強さを聴く。自動クレジット `Vocal: CHiAKi (DiffSinger)` と使用条件が最終配布・紹介文に残るようにする。利用できなければ無断で別のモデルに置き換えない。必要なら確認用の器楽ガイドを別名にする。

## 揺れ、発音、確度

`trace "$P" lead --channel side --tag side` のように `mid`、`side`、`left`、`right` を聴き比べる。試行ごとに別の `--tag` を使うと `trace-lead-side.csv`、`quality-lead-side.csv` のように残る。ステムは同じ時刻にそろえた24 kHzを使う。語頭の時刻や位相を変えず、上声の倍音を低声と誤認していないか調べる。

- `usable_fraction` が低ければ別候補、反復の別箇所、前後の声部を照合する。信頼できない部分は記譜音高を仮の中心にし、推定のまま残す。
- 信頼できる連続0.5秒以上から3〜9 Hzの揺れ候補と振れ幅を推定する。短音、ポルタメント、周期の不明な音もある。空欄を揺れなしと断定しない。音符内の位相と速度は10 ms刻みの曲線で確認する。
- `high_*` は4 kHz以上の成分を音の直前、入り、終わり、直後で測った値。打音や隣の声も入る。歌のモノラル版、左右差、合唱、伴奏、合成テイクの同じ時刻を聴く。子音の判定は確度とセットで残す。

## 歌詞を推定する場合

- 採譜で仮に書いた音節や合成歌唱は証拠から外す。言語がすべての声部で共通か、同じ歌詞を別言語で歌う可能性があるかを区別する。ユーザーが示した前提を保つ。
- 反復が同じ録音のコピーなら独立した証言として数えない。原音・異なる分離条件・左右の広がり・速度違いを比較する。自動認識は複数方式を使い、文字起こし、音素列、小節内の時刻を照合する。
- 子音の位置をドラム、無音区間、他パートと照合する。音節のまとまり、母音を何音にも延ばす箇所、語尾と次の語頭を区別する。語と録音の強制アラインメントはタイミングの検査用で、語が正しい証明にはならない。
- 提示順は時刻と小節、発音の読み、言語ごとの綴り候補、意味と根拠、確度と別解。切り出しで変わる単語、挨拶・字幕・定型文、歌のない場所にかかる語を確定しない。推測語を並べて文脈や翻訳を創作しない。
