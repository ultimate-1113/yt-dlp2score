"""Read every part in every rendered bar. Optionally prove a mix-preserving revision."""

import bisect
from collections import defaultdict
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
import math
import tempfile

import numpy as np
import soundfile as sf

from performance import Performance
from song import RATE, bounded, check, rows, save, sha, table
from spatial import rms, windows

CELL_HEADER = (
    "pass bar mark part start stop new_ids held_ids pedal_ids events attacks pitched_attacks "
    "nonzero_frames rms_dbfs peak_dbfs first_dbfs middle_dbfs last_dbfs right_minus_left_db "
    "worst_mono_fold_db worst_mono_frame mix_dbfs without_dbfs changed_frames changed_values max_delta"
).split()
EVENT_HEADER = (
    "pass bar part id lane midi start release pedal_end lane_step simultaneous_ids held_ids pedal_ids "
    "active_pitches same_midi_other_parts possible_lower_partials"
).split()


def ids(items):
    return " ".join(e.uid for e in items)


def events(take):
    """Score-side hints only. A lane is not a player. Do not count pedal as a finger."""
    active, last, seen = [], {}, set()
    starts = [w.start for w in take.spans]
    for t, items in groupby(sorted(take.events, key=lambda e: e.start), key=lambda e: e.start):
        w = take.spans[bisect.bisect_right(starts, t) - 1]
        new = list(items)
        active = [a for a in active if a.hold > t]
        lanes = defaultdict(list)
        for e in new:
            key = (w.lap, e.uid)
            check(key not in seen and type(w.bar) is int, f"duplicate or misplaced event {e.uid}")
            seen.add(key)
            lanes[e.part, e.lane].append(e.midi)
        sounding = active + new
        for e in new:
            key = (e.part, e.lane)
            step = None
            if e.lane is not None and len(lanes[key]) == 1 and e.midi is not None and last.get(key) is not None:
                step = e.midi - last[key]
            held = [a for a in active if a.part == e.part and a.stop > t]
            pedal = [a for a in active if a.part == e.part and a.stop <= t]
            attack = [a for a in new if a.part == e.part]
            pitches = {a.midi for a in held + attack if a.midi is not None}
            same, partials = [], []
            if e.midi is not None:
                for a in sounding:
                    if a.midi == e.midi and a.part != e.part:
                        same.append(a)
                    if a.midi is None or a.midi >= e.midi:
                        continue
                    ratio = 2 ** ((e.midi - a.midi) / 12)
                    h = round(ratio)
                    if 2 <= h <= 8 and abs(1200 * math.log2(ratio / h)) <= 35:
                        partials.append(f"{a.uid}*{h}")
            yield [w.lap, w.bar, e.part, e.uid, e.lane, e.midi, t, e.stop, e.hold, step,
                   ids(a for a in attack if a is not e), ids(held), ids(pedal), len(pitches),
                   ids(same), " ".join(partials)]
        active.extend(new)
        for key, pitches in lanes.items():
            last[key] = pitches[0] if len(pitches) == 1 else None


def transfer(pcm, moves):
    """Trial edit of aligned PCM24 slices. Components are signed, in normalised floating units."""
    result = {}
    for key, x in pcm.items():
        check(x.ndim == 2 and x.shape[1] == 2 and x.dtype.kind == "i" and len(x)
              and x.min() >= -(1 << 23) and x.max() < (1 << 23), f"invalid PCM24 slice: {key}")
        result[key] = x.astype("int64")
    check(result and len({x.shape for x in result.values()}) == 1, "use equal-length slices")
    for donor, receiver, component in moves:
        check(donor in pcm and receiver in pcm and donor != receiver, "choose two distinct parts")
        a = np.asarray(component)
        check(a.shape == pcm[donor].shape and a.dtype.kind == "f" and np.isfinite(a).all()
              and np.abs(a).max() <= 2, "invalid normalised transfer")
        delta = np.rint(a.astype("d") * (1 << 23)).astype("int64")
        result[donor] -= delta
        result[receiver] += delta
    for k, x in result.items():
        check(x.min() >= -(1 << 23) and x.max() < (1 << 23), f"transfer would clip {k}")
    return {k: x.astype("int32") for k, x in result.items()}


def limits(path, take):
    if path is None:
        return None
    regions = defaultdict(list)
    for item in rows(path):
        k, a, b = item["part"], int(item["start"]), int(item["stop"])
        ch = item.get("channel") or "LR"
        check(k in take.parts and 0 <= a < b <= take.frames and ch in ("L", "R", "LR"),
              "invalid allowed part, channel or frame range")
        regions[k].append((a, b, ch))
    check(regions, "empty edit list")
    return regions


ISSUE_HEADER = "issue target pass bar channel first_frame last_frame values worst_frame delta".split()


def record(issues, delta, w, name, target):
    for c, channel in enumerate("LR"):
        x = delta[:, c]
        indices = np.flatnonzero(x)
        if len(indices):
            i = np.argmax(np.abs(x))
            issues.append([name, target, w.lap, w.bar, channel, w.start + int(indices[0]),
                           w.start + int(indices[-1]), len(indices), w.start + int(i), int(x[i])])


def difference(k, w, x, previous, allowed, issues):
    if previous is None:
        return [None] * 3
    delta = x - previous
    changed = delta != 0
    count = int(np.count_nonzero(changed))
    if count and allowed is not None:
        outside = changed.copy()
        for start, stop, channels in allowed[k]:
            a, b = max(start, w.start), min(stop, w.stop)
            if b > a:
                for channel in channels:
                    outside[a - w.start : b - w.start, "LR".index(channel)] = False
        if outside.any():
            record(issues, np.where(outside, delta, 0), w, "edit outside allowed region", k)
    return [int(changed.any(axis=1).sum()), count, int(np.abs(delta).max())]


def read_span(take, streams, w, label, issues):
    n = w.stop - w.start
    data = {}
    for k, stream in streams.items():
        pcm = stream.read(n, dtype="int32", always_2d=True)
        check(len(pcm) == n, f"unexpected end of {k}")
        data[k] = pcm >> 8  # libsndfile left-justifies 24-bit integers.
    for k, parts in {"ensemble": take.parts, **take.groups}.items():
        total = np.zeros((n, 2), dtype="int64")
        for part in parts:
            total += data[part]
        if not np.array_equal(total, data[k]):
            record(issues, total - data[k], w, f"{label} sum mismatch", k)
    return data


def measurements(x, mix, floor, start):
    values = x / 8388608.0
    where, z = windows(values)
    active = np.flatnonzero(z[:, 0] >= floor)
    j = active[z[active, 3].argmin()] if len(active) else None
    left, right = rms(values[:, 0]), rms(values[:, 1])
    return [
        int((x != 0).any(axis=1).sum()), rms(values), round(20 * math.log10(max(1e-8, np.abs(values).max())), 4),
        *[rms(v) for v in np.array_split(values, 3)], round(right - left, 4),
        round(float(z[j, 3]), 4) if j is not None else None,
        start + int(where[j]) if j is not None else None, rms(mix - values),
    ]


def inspect(take, before, allowed, floor, issues):
    result, changed = [], set()
    cursor = defaultdict(int)
    with ExitStack() as stack:
        def streams(performance):
            return {k: stack.enter_context(sf.SoundFile(p)) for k, p in performance.files.items()}

        files = streams(take)
        old_files = streams(before) if before else None
        for w in take.spans:
            data = read_span(take, files, w, "current", issues)
            old = read_span(before, old_files, w, "previous", issues) if before else {}
            if before and not np.array_equal(data["ensemble"], old["ensemble"]):
                record(issues, data["ensemble"] - old["ensemble"], w, "approved mix mismatch", "ensemble")
            mix = data["ensemble"] / 8388608.0
            mix_level = rms(mix)
            for k in take.parts:
                part = take.by_part[k]
                while cursor[k] < len(part) and part[cursor[k]].hold <= w.start:
                    cursor[k] += 1
                new, held, pedal = [], [], []
                for i in range(cursor[k], len(part)):
                    e = part[i]
                    if e.start >= w.stop:
                        break
                    if e.start >= w.start:
                        new.append(e)
                    elif e.stop > w.start:
                        held.append(e)
                    elif e.hold > w.start:
                        pedal.append(e)
                stats = measurements(data[k], mix, floor, w.start)
                diff = difference(k, w, data[k], old.get(k), allowed, issues)
                if diff[1]:
                    changed.add(k)
                result.append([
                    w.lap, w.bar, w.mark, k, w.start, w.stop, ids(new), ids(held), ids(pedal),
                    len(new), len({e.start for e in new}),
                    len({(e.start, e.midi) for e in new if e.midi is not None}),
                    *stats[:-1], mix_level, stats[-1], *diff,
                ])
            del data, old
    return result, [k for k in take.parts if k in changed]


def audit(args):
    floor = bounded(args.floor_db, -150, 0, "invalid mono analysis floor")
    check(args.laps is None or 1 <= args.laps <= 100, "invalid laps")
    check(not args.allow or args.against, "--allow needs --against")
    take = Performance(args.performance, args.laps)
    before = Performance(args.against, take.laps) if args.against else None
    out = args.out.expanduser().resolve()
    check(not args.out.is_symlink() and not out.exists() and
          all(not t.release or not out.is_relative_to(t.release) for t in (take, before) if t),
          "use a new folder outside the releases")
    if before:
        check(before.frames == take.frames and set(before.parts) == set(take.parts)
              and before.groups == take.groups, "different length, parts or groups")
        check(take.fixed == before.fixed, "fixed files changed")
    allowed = limits(args.allow, take)
    event_rows = list(events(take))
    issues = []
    cells, changed = inspect(take, before, allowed, floor, issues)
    check(sum(r[CELL_HEADER.index("events")] for r in cells) == len(event_rows), "event coverage mismatch")
    current_errors = sum(r[7] for r in issues if r[:2] == ["current sum mismatch", "ensemble"])
    mix_errors = sum(r[7] for r in issues if r[0] == "approved mix mismatch")
    summary = dict(
        rate=RATE, frames=take.frames, laps=take.laps, parts=len(take.parts), groups=len(take.groups),
        bars=sum(type(w.bar) is int and w.bar > 0 for w in take.spans),
        body_cells=sum(type(w.bar) is int and w.bar > 0 for w in take.spans) * len(take.parts),
        pickup_cells=sum(w.bar == 0 for w in take.spans) * len(take.parts),
        tail_cells=sum(w.bar == "tail" for w in take.spans) * len(take.parts),
        pad_cells=sum(w.bar == "pad" for w in take.spans) * len(take.parts),
        cells=len(cells), events=len(event_rows), attacks=sum(r[CELL_HEADER.index("attacks")] for r in cells),
        mono_floor_dbfs=floor, passed=not issues, issue_rows=len(issues),
        sum_different_values=current_errors,
        sum_values_checked=2 * take.frames,
        compared_to_previous=bool(before),
        mix_different_values=mix_errors if before else None,
        changed_parts=changed if before else None,
        changed_cells=sum(bool(r[-2]) for r in cells) if before else None,
        allowed_sha256=sha(args.allow) if allowed is not None else None,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "report"
        folder.mkdir()
        table(folder / "issues.csv", ISSUE_HEADER, issues)
        table(folder / "cells.csv", CELL_HEADER, cells)
        table(folder / "events.csv", EVENT_HEADER, event_rows)
        save(folder / "summary.json", dict(**summary, inputs=take.inputs, fixed=take.fixed,
                                          previous_inputs=before.inputs if before else None))
        folder.rename(out)
    if issues:
        first = issues[0]
        raise ValueError(f"{first[0]}: {first[1]}, frame {first[5]}, {first[4]} "
                         f"({len(issues)} findings, see {out / 'issues.csv'})")
    return dict(output=str(out), **summary)
