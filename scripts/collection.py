"""Verified ZIP output. The practice layout contains only the selected performance's assets."""

import hashlib
from html import escape
import os
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
from urllib.parse import quote
import zipfile
from song import Song, load, check, sha
from notation import score_dir


def name(text):
    s = unicodedata.normalize("NFC", text)
    s = re.sub(r'[\\/:*?"<>|#%\x00-\x1f]', "_", s).strip(" .")
    check(s and len(s.encode("utf-8")) <= 150, "use a shorter non-empty display name")
    return s


def practice(root, files, player, title, edition):
    """Map the same stable numbers to scores, audio, groups and videos on every traversal."""
    cfg = load(root / "release.json")
    check(cfg.get("format") == 2, "use the standard ZIP for a legacy project")
    s = Song(root / "project")
    stem = name(title or s.title)
    edition = name(edition or "1周版")
    series = lambda label: stem + " " + label
    docs, qa = series("資料"), series("確認用")
    numbers = s.cfg.get("output_numbers", {})
    check(
        isinstance(numbers, dict)
        and all(
            k in s.labels and k != "ensemble" and type(i) is int and 0 < i <= 999
            for k, i in numbers.items()
        )
        and len(set(numbers.values())) == len(numbers),
        "output_numbers must contain distinct part IDs and numbers",
    )
    available = (i for i in range(1, 1000) if i not in numbers.values())
    labels = {"ensemble": "00-合奏"}
    for k in [*s.tracks, *s.groups]:
        i = numbers[k] if k in numbers else next(available)
        labels[k] = f"{i:02}-" + name(s.labels[k])
    mapped = {}

    def row(src, dst):
        check(src in files and src not in mapped, "unexpected or duplicated file " + src)
        mapped[src] = dst

    for n in cfg["laps"]:
        media = series(edition if n == 1 else f"{n}周版")
        sound = series(edition + " FLAC" if n == 1 else f"{n}周 音声")
        score = score_dir(n, cfg["laps"])
        for k, label in labels.items():
            for ext, sub in (("pdf", "01 楽譜"), ("musicxml", "06 MusicXML")):
                src = f"{score}/{k}.{ext}"
                if src in files:
                    dst = sub if n == 1 else "楽譜"
                    row(src, f"{media}/{dst}/{label}.{ext}")
            midi = "score.mid" if k == "ensemble" else f"midi/{k}.mid"
            row(f"{n}x/{midi}", f"{media}/05 MIDI/{label}.mid")
            if f"{n}x/video/{k}.mp4" in files:
                dst = "03 演奏動画" if n == 1 else "動画"
                row(f"{n}x/video/{k}.mp4", f"{media}/{dst}/{label}.mp4")
            for ext in ["flac", "mp3"]:
                for mode, sub in (("audio", "01 演奏音声"), ("practice", "02 練習用")):
                    src = f"{n}x/{mode}/{k}.{ext}"
                    if src not in files:
                        continue
                    if n == 1 and ext == "mp3":
                        dst = "02 演奏音声" if mode == "audio" else "04 練習用MP3"
                        row(src, f"{media}/{dst}/{label}.{ext}")
                    else:
                        row(src, f"{sound}/{sub}/{label}.{ext}")
        for what in ("events", "bars", "clicks"):
            row(f"{n}x/{what}.csv", f"{docs}/時刻表/{n}周-{what}.csv")
    for k, label in labels.items():
        # One pass is byte-identical to the corresponding master; don't store it twice.
        src = "master/" + k + ".flac"
        if 1 not in cfg["laps"]:
            row(src, f"{docs}/初回の素材/{label}.flac")
        else:
            check(files[src] == files["1x/audio/" + k + ".flac"], "master differs from single pass")
        row("master/loop/" + k + ".flac", f"{docs}/反復の素材/{label}.flac")
    for f, t in cfg["movies"].items():
        if "/" not in f:
            row(f, f"{series('長時間版')}/合奏-{int(t)}秒.mp4")
    row("credits.txt", docs + "/音源とクレジット.txt")
    for f in files:
        if f.startswith("project/"):
            row(f, docs + "/譜面データ/" + f[len("project/") :])
        elif f.startswith("diagnostics/"):
            row(f, qa + "/音色の確認/" + f[len("diagnostics/") :])
        elif f in ("rests.csv", "levels.csv", "qa.json", "sources.json", "release.json"):
            row(f, qa + "/" + f)
    extras = set(files) - set(mapped) - {"index.html"}
    check(
        extras <= ({"master/" + k + ".flac" for k in labels} if 1 in cfg["laps"] else set()),
        "unclassified release files: " + str(sorted(extras)[:3]),
    )

    # Paths are relative to the index or each player's containing folder.
    def url(path):
        return "../" + quote(path, safe="/-_.")

    pages = {}
    display = {v: u for u, v in mapped.items()}
    check(len(display) == len(mapped), "colliding file names")

    def render(initial=None):
        return player(s, root, cfg, {k: url(v) for k, v in mapped.items()}, initial)

    for n in cfg["laps"]:
        folder = series(edition if n == 1 else f"{n}周版")
        key = f"{folder}/再生.html"
        check(key not in pages, "use distinct edition labels")
        pages[key] = render(n)
    doc = render()
    folders = {}
    for dst in sorted([*display, *pages]):
        folder, leaf = dst.rsplit("/", 1)
        folders.setdefault(folder, []).append(
            f'<li><a href="{escape(url(dst), quote=True)}">{escape(leaf)}</a></li>'
        )
    listing = ["<section><h2>ファイル一覧</h2>"]
    for path, links in folders.items():
        listing.append(
            f"<details><summary>{escape(path)}　{len(links)}件</summary><ul>{''.join(links)}</ul></details>"
        )
    listing.append("</section>")
    doc = doc.replace("<script>", "\n".join(listing) + "\n<script>", 1)
    doc = doc.replace(
        "<style>",
        "<style>details{padding:9px;overflow-wrap:anywhere}summary{cursor:pointer}li{padding:9px 0}li a{padding:5px;display:inline-block}",
        1,
    )
    pages[docs + "/目次.html"] = doc
    guide = [
        stem,
        "",
        f"ZIP全体を展開し、「{docs}」の「目次.html」を開いてください。",
        "画面で周回、小節、パートを選べます。音源と譜面はフォルダーから直接開けます。",
        "演奏音声はクリックなしです。練習用には譜面に合わせた予備拍と休みのクリックが入ります。",
        f"初回は第1〜{s.n}小節を演奏します。",
    ]
    if max(cfg["laps"]) > 1 or cfg.get("durations"):
        guide.append(f"2周目以降は第{s.repeat_from}〜{s.n}小節を繰り返します。")
    guide.extend(
        [
            "「反復の素材」は前周との重ね合わせ用で、末尾に余韻を含みます。",
            "まとめた音声や合奏は、個別パートの合計に重ねないでください。",
            "",
            *[
                labels[k]
                + (" （" + "、".join(s.labels[m] for m in s.groups[k]) + "）" if k in s.groups else "")
                for k in sorted(labels, key=labels.get)
            ],
        ]
    )
    pages["はじめに.txt"] = "\n".join(guide) + "\n"
    return display, {k: v.encode("utf-8") for k, v in pages.items()}


def package(folder, archive, player, layout="standard", title=None, edition=None):
    folder = folder.resolve()
    check(
        not archive.exists() and not archive.is_symlink() and not archive.resolve().is_relative_to(folder),
        "write a new zip outside the release",
    )
    files = load(folder / "hashes.json")
    check(
        set(files)
        == {
            f.relative_to(folder).as_posix()
            for f in folder.rglob("*")
            if f.is_file() and f != folder / "hashes.json" and f.name != ".DS_Store"
        },
        "release contents changed",
    )
    if layout == "practice":
        mapped, pages = practice(folder, files, player, title, edition)
    else:
        check(not title and not edition, "--title and --edition require --layout practice")
        files["hashes.json"] = sha(folder / "hashes.json")
        mapped, pages = {"score/" + key: key for key in files}, {}
    names = [*mapped, *pages]
    check(
        len({unicodedata.normalize("NFC", x.casefold()) for x in names}) == len(names),
        "archive names would collide",
    )
    check(
        all(
            not Path(n).is_absolute()
            and ".." not in Path(n).parts
            and all(len(p.encode()) <= 255 for p in Path(n).parts)
            for n in names
        ),
        "unsafe or long ZIP member",
    )
    digests = {k: files[v] for k, v in mapped.items()}
    with tempfile.TemporaryDirectory(prefix=".score-pack-", dir=archive.parent) as td:
        tmp = Path(td) / "archive.zip"
        with zipfile.ZipFile(tmp, "x", allowZip64=True, compression=zipfile.ZIP_DEFLATED) as z:
            for dst, src in sorted(mapped.items()):
                f = folder / src
                check(f.resolve() == f and f.resolve().is_relative_to(folder), "unsafe release path")
                store = f.suffix in (".flac", ".mp4", ".pdf", ".mp3")
                z.write(f, dst, zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED)
            for dst, content in pages.items():
                z.writestr(dst, content)
                digests[dst] = hashlib.sha256(content).hexdigest()
        with zipfile.ZipFile(tmp) as z:
            check(
                len(z.namelist()) == len(digests) and set(z.namelist()) == set(digests),
                "ZIP contents changed",
            )
            for member, h in digests.items():
                with z.open(member) as f:
                    # Reading through EOF also performs the ZIP CRC check.
                    check(hashlib.file_digest(f, "sha256").hexdigest() == h, "ZIP data mismatch: " + member)
        try:
            os.link(tmp, archive)
        except OSError:
            with archive.open("xb") as out, tmp.open("rb") as src:
                shutil.copyfileobj(src, out, 1024 * 1024)
            check(sha(tmp) == sha(archive), "ZIP copy mismatch")
    return dict(
        archive=str(archive),
        layout=layout,
        files=len(names),
        size=archive.stat().st_size,
        sha256=sha(archive),
    )
