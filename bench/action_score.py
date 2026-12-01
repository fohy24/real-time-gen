"""Phase 4 action scorer: did each requested action happen, how fast, how big, and did she let go of it?

  ~/src/rtg-pose/.venv/bin/python -I bench/action_score.py <tag> [<tag> ...] [--plot] [--quiet]
  -> bench/runs/<tag>_actions.csv (one row per action), a summary line per run, and with --plot
     bench/runs/frames/<tag>_features.png (feature curves with the actions shaded)

Needs <tag>_pose.npz (bench/pose_track.py) and the run's own log: <tag>_director.json (plugin runs:
tests/run_plugin.py, sends as the UI makes them) or <tag>.csv with an `action` column (bench session runs).

Per frame, from MediaPipe's body landmarks (lengths in shoulder widths S, the run's median):
  raise       highest visible hand above the shoulder line (0 = shoulder height, > 0 above)
  hands_dist  distance between the two hands (clap)
  cross       both hands across the body's midline (> 0 = arms crossed)
  lateral     furthest visible hand from the midline, sideways (point)
  neck        shoulders below the ears (a shrug lowers it)
  hand_mouth  nearest hand to the mouth (drink)
  hand_head   highest hand near the head, above eye level (> 0 = hand above the eyes: scratch head)
and from the face landmarker: yaw / pitch (degrees), jawOpen and smile blendshapes.

Per action (the window runs from the send to the end of the director's planned duration + 1 s, and stops at the
next send):
  success   the action's own signature reached its threshold (SPEC below; thresholds calibrated by eye on frames)
  onset_s   send -> first frame where that feature has moved > `onset` from its value just before the send, for
            2 frames running. Headless runs only measure the model's part: it excludes Scope's queue and WebRTC.
  peak      the signature's extreme in the window (feature units)
  release_s planned end of the action -> the feature back near neutral (plugin runs). Missing = it lingered.
  motion    mean upper-body keypoint speed (S per second) during the window; neutral motion is the run's idle level.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
CHUNK_S = 12 / 16

# key, sent-text pattern (plugin runs; bench runs use the session's step names)
ACTION_KEYS = [
    ("wave", r"\bwav(e|es|ing)\b"),
    ("nod", r"\bnod"),
    ("laugh", r"\blaugh"),
    ("arms_crossed", r"\bcross(es|ed|ing)?\b.*\barms?\b|\barms? crossed"),
    ("clap", r"\bclap"),
    ("point", r"\bpoint"),
    ("shrug", r"\bshrug"),
    ("drink", r"\b(drink\w*|sip\w*|mug|coffee|tea|cup)\b"),
    ("scratch_head", r"\bscratch"),
    ("look", r"\b(look\w*|turn\w*|rotat\w*|glance\w*)\b"),
]
BENCH_NAMES = {"look_left": "look", "look_right": "look", "point_left": "point", "point_right": "point"}

# key: (feature, sense, onset delta, success test on the window). sense +1: the action raises the feature.
# Calibrated by eye on frames of the Phase 3 seed runs and the director run (bench/results.md, Phase 4). At 320x576
# the shoulders span ~0.57 of the frame width, so a hand can't get further than ~0.87 S sideways before it leaves the
# frame: pointing is "a hand raised at the side", not an extended arm.
def _frac(cond: np.ndarray, n: int = 3) -> bool:
    """cond holds for at least n frames running (one-frame landmark glitches don't count)."""
    run = 0
    for c in cond:
        run = run + 1 if c else 0
        if run >= n:
            return True
    return False


SPEC = {
    "wave": ("raise", +1, 0.30, lambda w, n: _frac((w["raise"] >= -0.25) & (w["lateral"] >= 0.45))),
    "clap": ("hands_dist", -1, 0.30, lambda w, n: _frac((w["hands_dist"] <= 0.40) & (w["raise"] >= -1.2))),
    "arms_crossed": ("cross", +1, 0.25, lambda w, n: _frac(w["cross"] >= 0.25)),
    "point": ("lateral", +1, 0.20, lambda w, n: _frac((w["lateral"] >= 0.75) & (w["raise"] >= -0.6)
                                                      & (w["hand_mouth"] >= 0.6))),
    "shrug": ("both_up", +1, 0.40, lambda w, n: _frac((w["both_up"] >= -0.9) & (w["hands_dist"] >= 0.8))
              or n["neck"] - np.nanmin(w["neck"]) >= 0.10),
    "drink": ("hand_mouth", -1, 0.30, lambda w, n: _frac(w["hand_mouth"] <= 0.50)),
    "scratch_head": ("hand_beside_head", +1, 0.30, lambda w, n: _frac(w["hand_beside_head"] >= -0.5)),
    "look": ("yaw_dev", +1, 8.0, lambda w, n: _frac(w["yaw_dev"] >= 20.0, 2)),
    "nod": ("pitch_dev", +1, 4.0, lambda w, n: np.nanmax(w["pitch"]) - np.nanmin(w["pitch"]) >= 8.0),
    # jawOpen stays low at this face size: a clear open-mouth laugh peaked at 0.21, a closed grin at 0.05-0.10
    "laugh": ("jaw", +1, 0.08, lambda w, n: _frac((w["jaw"] >= 0.15) & (w["smile"] >= 0.4), 2)),
}
FEATURES = ["raise", "hands_dist", "cross", "lateral", "neck", "hand_mouth", "hand_head", "yaw", "pitch", "jaw",
            "smile", "motion"]
DEBUG = False


def action_key(text: str) -> str | None:
    t = (text or "").lower()
    t = BENCH_NAMES.get(t, t)
    if t in SPEC:
        return t
    for key, pat in ACTION_KEYS:
        if re.search(pat, t):
            return key
    return None


def _fill(a: np.ndarray, v: float) -> np.ndarray:
    return np.where(np.isnan(a), v, a)


def features(tag: str) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    z = np.load(RUNS / f"{tag}_pose.npz")
    t = z["t"]
    W, H = float(z["width"]), float(z["height"])
    p = z["pose"].astype(np.float64)
    xy = p[..., :2] * np.array([W, H])
    vis = p[..., 3]
    ls, rs = xy[:, 11], xy[:, 12]
    sh_ok = (vis[:, 11] > 0.5) & (vis[:, 12] > 0.5)
    S = float(np.nanmedian(np.linalg.norm(ls - rs, axis=1)[sh_ok])) if sh_ok.any() else W / 3
    mid = (ls + rs) / 2

    def hand(w, i, k):
        return xy[:, [w, i, k]].mean(axis=1), vis[:, w] > 0.5

    hl, okl = hand(15, 19, 17)
    hr, okr = hand(16, 20, 18)
    nan = np.full(len(t), np.nan)
    raise_l = np.where(okl, (mid[:, 1] - hl[:, 1]) / S, nan)
    raise_r = np.where(okr, (mid[:, 1] - hr[:, 1]) / S, nan)
    f: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"):
        f["raise"] = _fill(np.fmax(raise_l, raise_r), -3.0)
        f["hands_dist"] = _fill(np.where(okl & okr, np.linalg.norm(hl - hr, axis=1) / S, nan), 3.0)
        lat_l = np.where(okl, np.abs(hl[:, 0] - mid[:, 0]) / S, nan)
        lat_r = np.where(okr, np.abs(hr[:, 0] - mid[:, 0]) / S, nan)
        f["lateral"] = _fill(np.fmax(lat_l, lat_r), 0.0)
        ears = (xy[:, 7] + xy[:, 8]) / 2
        f["neck"] = (mid[:, 1] - ears[:, 1]) / S
        mouth = (xy[:, 9] + xy[:, 10]) / 2
        dm_l = np.where(okl, np.linalg.norm(hl - mouth, axis=1) / S, nan)
        dm_r = np.where(okr, np.linalg.norm(hr - mouth, axis=1) / S, nan)
        f["hand_mouth"] = _fill(np.fmin(dm_l, dm_r), 3.0)
        eyes = (xy[:, 2] + xy[:, 5]) / 2
        nose = xy[:, 0]
        hh_l = np.where(okl & (np.abs(hl[:, 0] - nose[:, 0]) < 1.2 * S), (eyes[:, 1] - hl[:, 1]) / S, nan)
        hh_r = np.where(okr & (np.abs(hr[:, 0] - nose[:, 0]) < 1.2 * S), (eyes[:, 1] - hr[:, 1]) / S, nan)
        f["hand_head"] = _fill(np.fmax(hh_l, hh_r), -3.0)
        # scratching / touching the head: a hand beside the head (not in front of the mouth), wrist up to chin level
        sh_l = np.where(okl & (np.abs(hl[:, 0] - nose[:, 0]) >= 0.25 * S) & (np.abs(hl[:, 0] - nose[:, 0]) <= 1.0 * S),
                        (eyes[:, 1] - hl[:, 1]) / S, nan)
        sh_r = np.where(okr & (np.abs(hr[:, 0] - nose[:, 0]) >= 0.25 * S) & (np.abs(hr[:, 0] - nose[:, 0]) <= 1.0 * S),
                        (eyes[:, 1] - hr[:, 1]) / S, nan)
        f["hand_beside_head"] = _fill(np.fmax(sh_l, sh_r), -3.0)
        # crossed arms hide a wrist, so use the forearms: both point inward from the elbows and lie about level
        # (prayer hands / clasped hands point up to the chest instead). Wrists are used even when "invisible".
        el_l, el_r, wr_l, wr_r = xy[:, 13], xy[:, 14], xy[:, 15], xy[:, 16]
        # arms crossed low sit at the frame's bottom edge: MediaPipe still places the elbows (presence) but rates
        # them barely visible, so use presence here, and require both wrists inside the frame
        pres = p[..., 4]
        elbows = ((pres[:, 13] > 0.5) & (pres[:, 14] > 0.5) & (wr_l[:, 1] < 0.98 * H) & (wr_r[:, 1] < 0.98 * H))
        in_l = (el_l[:, 0] - wr_l[:, 0]) / S
        in_r = (wr_r[:, 0] - el_r[:, 0]) / S
        level = (np.abs(wr_l[:, 1] - el_l[:, 1]) / S <= 0.6) & (np.abs(wr_r[:, 1] - el_r[:, 1]) / S <= 0.6)
        f["cross"] = np.where(elbows, np.fmin(in_l, in_r) - np.where(level, 0.0, 1.0), -2.0)
        # both hands up in front of the body and apart (shrug with open palms)
        f["both_up"] = _fill(np.where(okl & okr, np.fmin(raise_l, raise_r), nan), -3.0)
        rot = z["face_rot"].astype(np.float64)
        f["yaw"], f["pitch"] = rot[:, 0], rot[:, 1]
        names = [str(n) for n in z["face_names"]]
        bs = z["face_bs"].astype(np.float64)
        f["jaw"] = bs[:, names.index("jawOpen")] if "jawOpen" in names else nan
        f["smile"] = (bs[:, names.index("mouthSmileLeft")] + bs[:, names.index("mouthSmileRight")]) / 2 \
            if "mouthSmileLeft" in names else nan
        kp = [0, 11, 12, 13, 14, 15, 16]
        d = np.linalg.norm(np.diff(xy[:, kp], axis=0), axis=2) / S
        good = (vis[1:, kp] > 0.5) & (vis[:-1, kp] > 0.5)
        dt = np.diff(t)
        n_good = good.sum(axis=1)
        sp = np.where(n_good > 0, np.where(good, d, 0.0).sum(axis=1) / np.maximum(1, n_good), np.nan)
        f["motion"] = np.concatenate([[0.0], sp / np.where(dt > 0, dt, np.nan)])
    return t, f, S


def chunk_starts(tag: str) -> tuple[list[dict], list[float]]:
    rows = list(csv.DictReader((RUNS / f"{tag}.csv").open()))
    starts, pos = [], 0
    for r in rows:
        starts.append(pos / 16)
        pos += int(r["frames"])
    return rows, starts


def _director_module():
    import importlib
    import sys

    src = Path(__file__).resolve().parents[1] / "plugins" / "rtg-character" / "src" / "rtg_character"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return importlib.import_module("director")


def e2e_segments(tag: str, t_end: float) -> tuple[list[dict], list[tuple[float, float]]]:
    """End-to-end runs (tests/webrtc_e2e.py --save): sends and frames on the viewer's clock. The planned length of
    each action comes from the plugin's own director rules (the library flag from the run's load params)."""
    d = _director_module()
    e = json.loads((RUNS / f"{tag}_e2e_sends.json").read_text())
    load = e.get("load") or {}
    lib = bool(load.get("action_library", LIBRARY_DEFAULT))
    rel = bool(load.get("release", RELEASE_DEFAULT))
    sends = e["sends"]
    segs, neutral = [], []
    for k, (t0, text) in enumerate(sends):
        t_next = sends[k + 1][0] if k + 1 < len(sends) else t_end
        dr = d.Director(d.CharacterText("a woman", "", "", ""), library=lib, release=rel)
        cmd = dr.send(text, 0)
        if cmd.kind != "action":
            continue
        # the viewer sees a send ~1 s later than it is made (current chunk, the switch chunk, the queue):
        # shift the planned end by that much so the window and the release check cover what is on screen
        planned = t0 + 1.0 + (cmd.chunks * CHUNK_S if cmd.chunks else (t_next - t0))
        tail = planned + (dr.release_chunks * CHUNK_S if (rel and cmd.release) else 0.0)
        segs.append({"key": action_key(text), "label": text, "t0": t0, "t_end": min(planned, t_next),
                     "t_next": t_next, "hold": cmd.chunks is None})
        if t_next - tail > 2.0:
            neutral.append((tail + 2.0, t_next))
    return segs, neutral


# what the plugin did when an e2e run didn't pass the flag explicitly (keep in step with pipeline.py; Phase 4 on)
LIBRARY_DEFAULT = True
RELEASE_DEFAULT = True


def segments(tag: str) -> tuple[list[dict], list[tuple[float, float]]]:
    """Actions to score, plus the time spans that count as neutral (the run's reference pose)."""
    if (RUNS / f"{tag}_e2e_sends.json").exists():
        z = np.load(RUNS / f"{tag}_pose.npz")
        return e2e_segments(tag, float(z["t"][-1]))
    rows, starts = chunk_starts(tag)
    end_t = starts[-1] + int(rows[-1]["frames"]) / 16
    t_of = lambda c: starts[c] if c < len(starts) else end_t  # noqa: E731
    segs, neutral = [], []
    dj = RUNS / f"{tag}_director.json"
    if dj.exists():  # plugin run: the director's commands
        d = json.loads(dj.read_text())
        log, trace = d["log"], d["trace"]
        for k, e in enumerate(log):
            t0 = t_of(e["chunk"])
            t_next = t_of(log[k + 1]["chunk"]) if k + 1 < len(log) else end_t
            if e["kind"] != "action":
                continue
            planned = t0 + (e["chunks"] * CHUNK_S if e["chunks"] else (t_next - t0))
            segs.append({"key": action_key(e["sent"]), "label": e["sent"], "t0": t0,
                         "t_end": min(planned, t_next), "t_next": t_next, "hold": e["chunks"] is None})
        # neutral reference: neutral-phase chunks at least 2 s after a return to neutral
        last_act = -1e9
        for c, tr in enumerate(trace):
            if tr["phase"] != "neutral":
                last_act = t_of(c + 1)
            elif t_of(c) - last_act >= 2.0:
                neutral.append((t_of(c), t_of(c + 1)))
    else:  # bench session run: consecutive steps
        cur = None
        for c, r in enumerate(rows):
            a = r.get("action") or ""
            if cur and cur["name"] == a:
                cur["c1"] = c
                continue
            cur = {"name": a, "c0": c, "c1": c}
            segs.append(cur)
        out = []
        for k, s in enumerate(segs):
            t0, t1 = t_of(s["c0"]), t_of(s["c1"] + 1)
            if s["name"] == "idle":
                if t1 - t0 > 3:
                    neutral.append((t0 + 2.0, t1))
                continue
            # steps run back to back: the window ends with the step (the next action's response starts there)
            out.append({"key": action_key(s["name"]), "label": s["name"], "t0": t0, "t_end": t1,
                        "t_next": t1, "hold": False})
        segs = out
    return segs, neutral


def mask(t: np.ndarray, spans) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for a, b in spans:
        m |= (t >= a) & (t < b)
    return m


def score(tag: str, plot: bool = False, quiet: bool = False) -> dict:
    t, f, S = features(tag)
    segs, neutral = segments(tag)
    nm = mask(t, neutral)
    if nm.sum() < 16:
        nm = t < 2.0
    ref = {k: float(np.nanmedian(v[nm])) for k, v in f.items()}
    rows = []
    for s in segs:
        if s["t0"] < 0.5:  # the stream's starting prompt, not a send
            continue
        key = s["key"]
        win = (t >= s["t0"]) & (t < min(s["t_end"] + 1.0, s["t_next"]))
        pre = (t >= s["t0"] - 0.75) & (t < s["t0"])
        motion = float(np.nanmean(f["motion"][win])) if win.any() else math.nan
        row = {"action": key or "other", "sent": s["label"], "t0": round(s["t0"], 2),
               "dur": round(s["t_end"] - s["t0"], 2), "success": "", "onset_s": "", "peak": "", "release_s": "",
               "motion": round(motion, 2), "_gap": s["t_next"] - s["t_end"]}
        if key is None or not win.any():
            rows.append(row)
            continue
        feat, sense, delta, test = SPEC[key]
        w = {k: v[win] for k, v in f.items()}
        base_yaw = float(np.nanmedian(f["yaw"][pre])) if pre.any() else ref["yaw"]
        base_pitch = float(np.nanmedian(f["pitch"][pre])) if pre.any() else ref["pitch"]
        w["yaw_dev"] = np.abs(w["yaw"] - base_yaw)
        w["pitch_dev"] = np.abs(w["pitch"] - base_pitch)
        ok = bool(test(w, ref))
        series = w[feat]
        peak = float(np.nanmax(series) if sense > 0 else np.nanmin(series))
        # onset: the signature leaves its pre-send value by more than delta, for 2 frames running
        if feat in ("yaw_dev", "pitch_dev"):
            dev = series
        else:
            b = float(np.nanmedian(f[feat][pre])) if pre.any() else ref[feat]
            dev = (series - b) * sense
        onset = math.nan
        tw = t[win]
        hit = np.nan_to_num(dev, nan=-1e9) > delta
        for i in range(len(hit) - 1):
            if hit[i] and hit[i + 1]:
                onset = float(tw[i] - s["t0"])
                break
        # release: after the planned end, back within delta of neutral for 3 frames (before the next send)
        release = math.nan
        if feat not in ("yaw_dev", "pitch_dev") and not s["hold"]:
            after = (t >= s["t_end"]) & (t < s["t_next"])
            if after.any():
                back = np.abs(f[feat][after] - ref[feat]) <= max(delta, abs(peak - ref[feat]) * 0.3)
                ta = t[after]
                for i in range(len(back) - 2):
                    if back[i] and back[i + 1] and back[i + 2]:
                        release = float(ta[i] - s["t_end"])
                        break
        row.update(success=int(ok), onset_s="" if math.isnan(onset) or not ok else round(onset, 2),
                   peak=round(peak, 2), release_s="" if math.isnan(release) else round(release, 2))
        if DEBUG:
            row["_peaks"] = (f"raise {np.nanmax(w['raise']):.2f} hd {np.nanmin(w['hands_dist']):.2f} "
                             f"cross {np.nanmax(w['cross']):.2f} lat {np.nanmax(w['lateral']):.2f} "
                             f"neck {ref['neck'] - np.nanmin(w['neck']):+.2f} hm {np.nanmin(w['hand_mouth']):.2f} "
                             f"hbh {np.nanmax(w['hand_beside_head']):.2f} bu {np.nanmax(w['both_up']):.2f} "
                             f"yaw {np.nanmax(w['yaw_dev']):.0f} "
                             f"pp {np.nanmax(w['pitch']) - np.nanmin(w['pitch']):.0f} jaw {np.nanmax(w['jaw']):.2f} "
                             f"smile {np.nanmax(w['smile']):.2f}")
        rows.append(row)
    out = RUNS / f"{tag}_actions.csv"
    with out.open("w", newline="") as fh:
        fields = [k for k in (rows[0] if rows else {"action": 0}) if not k.startswith("_")]
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    scored = [r for r in rows if r["success"] != ""]
    succ = sum(r["success"] for r in scored)
    onsets = [r["onset_s"] for r in scored if r["onset_s"] != ""]
    # lingering only means something when neutral time follows the action (not in back-to-back bench steps)
    lingered = sum(1 for r in scored if r["release_s"] == "" and r["action"] not in ("look", "nod")
                   and r["_gap"] >= 1.5)
    rel = [r["release_s"] for r in scored if r["release_s"] != "" and r["_gap"] >= 1.5 and r["success"]]
    idle_motion = float(np.nanmedian(f["motion"][nm]))
    act_motion = float(np.nanmedian([r["motion"] for r in scored])) if scored else math.nan
    summ = {"tag": tag, "actions": len(scored), "success": succ,
            "success_pct": round(100 * succ / len(scored), 1) if scored else math.nan,
            "onset_median_s": round(float(np.median(onsets)), 2) if onsets else math.nan,
            "onset_max_s": round(float(np.max(onsets)), 2) if onsets else math.nan,
            "lingered": lingered, "release_median_s": round(float(np.median(rel)), 2) if rel else math.nan,
            "idle_motion": round(idle_motion, 3), "action_motion": round(act_motion, 3),
            "S_px": round(S, 1), "per_action": [(r["action"], r["success"], r["onset_s"]) for r in scored]}
    if not quiet:
        print(f"=== {tag}: {succ}/{len(scored)} actions ({summ['success_pct']}%), onset median {summ['onset_median_s']} s "
              f"(max {summ['onset_max_s']}), lingered {lingered}, release median {summ['release_median_s']} s, "
              f"motion idle {idle_motion:.3f} / actions {act_motion:.3f} S/s")
        for r in rows:
            print(f"  {r['t0']:6.2f}s {r['action']:13s} ok={r['success']!s:2s} onset={r['onset_s']!s:5s} "
                  f"peak={r['peak']!s:6s} release={r['release_s']!s:5s} motion={r['motion']:.2f}  {r['sent'][:60]}")
            if r.get("_peaks"):
                print(f"           {r['_peaks']}")
    if plot:
        _plot(tag, t, f, segs, neutral)
    return summ


def _plot(tag, t, f, segs, neutral) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["raise", "hands_dist", "cross", "lateral", "neck", "hand_mouth", "hand_head", "yaw", "pitch", "jaw", "motion"]
    fig, axes = plt.subplots(len(names), 1, figsize=(max(12, t[-1] / 5), 1.6 * len(names)), sharex=True)
    for ax, n in zip(axes, names):
        ax.plot(t, f[n], lw=0.8)
        ax.set_ylabel(n, fontsize=8)
        for a, b in neutral:
            ax.axvspan(a, b, color="0.9", lw=0)
        for s in segs:
            ax.axvspan(s["t0"], s["t_end"], color="tab:orange", alpha=0.15, lw=0)
    for s in segs:
        axes[0].text(s["t0"], axes[0].get_ylim()[1], s["key"] or "other", fontsize=7, va="top")
    axes[-1].set_xlabel("s")
    fig.tight_layout()
    (RUNS / "frames").mkdir(exist_ok=True)
    fig.savefig(RUNS / "frames" / f"{tag}_features.png", dpi=80)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--debug", action="store_true", help="print every feature's extreme per action (calibration)")
    a = ap.parse_args()
    global DEBUG
    DEBUG = a.debug
    summs = [score(tag, a.plot, a.quiet) for tag in a.tags]
    if len(summs) > 1:
        tot = sum(s["actions"] for s in summs)
        ok = sum(s["success"] for s in summs)
        onsets = [o for s in summs for _, _, o in s["per_action"] if o != ""]
        print(f"=== all: {ok}/{tot} ({100 * ok / max(1, tot):.0f}%), onset median {np.median(onsets) if onsets else math.nan:.2f} s "
              f"(p90 {np.percentile(onsets, 90) if onsets else math.nan:.2f}), lingered {sum(s['lingered'] for s in summs)}, "
              f"idle motion {np.median([s['idle_motion'] for s in summs]):.3f}")
        per: dict[str, list[int]] = {}
        for s in summs:
            for k, v, _ in s["per_action"]:
                per.setdefault(k, []).append(v)
        print("    per action: " + "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in per.items()))


if __name__ == "__main__":
    main()
