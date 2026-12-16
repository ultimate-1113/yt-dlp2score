"""Re-render the masters from a production-only copy. No reference path is given to the child."""

from pathlib import Path
import hashlib
import os
import subprocess
import sys
import tempfile


def isolated(tmp, bank):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from song import Song
    from mix import master

    project = tmp / "project"
    s = Song(project)
    master(s, tmp / "master", bank)


def reproduce(s, folder, bank=None):
    import numpy as np
    import soundfile as sf
    from song import load, sha, check

    manifest = load(folder / "release.json")
    check(manifest.get("format") == 2, "rebuild older editions with the renderer they were created with")
    allowed = {"song.json", "notes.csv"} | {"controls/" + k + ".csv" for k in s.tracks}
    inputs = manifest["inputs"]
    check({"song.json", "notes.csv"} <= set(inputs) <= allowed, "unexpected input in production manifest")
    if bank:
        bank = Path(bank).expanduser().resolve()
        check(
            (bank / "bank.json").is_file() and not bank.is_relative_to(folder.resolve()),
            "provide an independent bank folder",
        )
    report = {}
    with tempfile.TemporaryDirectory(prefix="score-rebuild-") as work:
        tmp = Path(work)
        for name, h in inputs.items():
            src = s.root / name
            dst = tmp / "project" / name
            check(src.resolve() == src and sha(src) == h, "invalid production input")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        args = [sys.executable, "-I", "-B", str(Path(__file__).resolve())]
        if bank:
            args.append(str(bank))
        # A separate process also resets the procedural generators and model sessions.
        subprocess.run(
            args,
            cwd=tmp,
            check=True,
            env={
                k: v
                for k, v in os.environ.items()
                if k
                in (
                    "PATH",
                    "HOME",
                    "TMPDIR",
                    "Y2S_THREADS",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "DYLD_FALLBACK_LIBRARY_PATH",
                    "LANG",
                    "SYSTEMROOT",
                )
            },
        )
        check(
            load(folder / "sources.json") == load(tmp / "sources.json"),
            "instrument bank or chosen samples differ",
        )
        for rel in ("master", "master/loop"):
            for k in s.labels:
                name = f"{rel}/{k}.flac"
                digest = hashlib.sha256()
                with sf.SoundFile(folder / name) as a, sf.SoundFile(tmp / name) as b:
                    check(
                        (a.samplerate, a.frames, a.channels, a.subtype)
                        == (b.samplerate, b.frames, b.channels, b.subtype),
                        f"rebuilt format differs in {name}",
                    )
                    while a.tell() < a.frames:
                        x = a.read(48000, dtype="int32")
                        y = b.read(48000, dtype="int32")
                        check(
                            np.array_equal(x, y),
                            f"rebuilt PCM differs in {name}, near sample {a.tell() - len(x)}",
                        )
                        digest.update(x.astype("<i4", copy=False).tobytes())
                report[name] = digest.hexdigest()
    return dict(
        process="isolated production copy",
        project_inputs=sorted(inputs),
        matched_stereo_pcm=len(report),
        sha256_s32le=report,
    )


if __name__ == "__main__":
    isolated(Path.cwd(), Path(sys.argv[1]) if len(sys.argv) > 1 else None)
