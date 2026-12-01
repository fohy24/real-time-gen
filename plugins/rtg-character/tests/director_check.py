"""Director checks without a GPU: library matching, captions, phases with release. Stdlib only.

  python plugins/rtg-character/tests/director_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rtg_character"))
import director as d  # noqa: E402

CHAR = ("A realistic video of a woman in her late 20s with shoulder-length wavy copper-auburn hair, wearing a chunky "
        "mustard-yellow knit sweater and small gold hoop earrings")
SCENE = "standing in front of a plain light-grey studio backdrop, soft even light, waist-up shot, static camera"

LIB = {
    "wave": "wave", "Wave at the camera!": "wave", "say hi": "wave", "keeps waving": "wave", "wave twice": "wave",
    "nod": "nod", "nods twice": "nod", "laugh": "laugh", "look to the left": "look_left",
    "turn your head to the right": "look_right", "cross your arms": "arms_crossed",
    "crosses her arms over her chest": "arms_crossed", "clap your hands": "clap", "point to the left": "point_left",
    "point at me": "point", "shrug": "shrug", "shrug your shoulders": "shrug", "drink some coffee": "drink",
    "take a sip": "drink", "drink from a mug": "drink", "scratch your head": "scratch_head",
    # detail beyond the plain command keeps the user's words
    "wave with your left hand": None, "nod and smile": None, "points at the door behind her": None,
    "wearing a red leather jacket": None,
}


def main() -> None:
    bad = 0
    for cmd, want in LIB.items():
        got = d.library_match(cmd)
        key = got.key if got else None
        flag = "ok " if key == want else "BAD"
        bad += key != want
        print(f"{flag} {cmd!r:40s} -> {key} ({d.normalise_command(cmd)!r})")
    dr = d.Director(d.CharacterText.from_package(CHAR, SCENE), library=True, release=True)
    seq = []
    for chunk in range(0, 30):
        if chunk == 0:
            dr.send("cross your arms", chunk)
        if chunk == 12:
            dr.send("keeps waving", chunk)
        if chunk == 18:
            dr.send("stop", chunk)
        if chunk == 24:
            dr.send("nod twice", chunk)
        seq.append(dr.prompt(chunk)[1])
    print(" ".join(f"{i}:{p[0]}" for i, p in enumerate(seq)))
    want_seq = (["action"] * 5 + ["release"] * 2 + ["neutral"] * 5 + ["hold"] * 6 + ["release"] * 2
                + ["neutral"] * 4 + ["action"] * 6)
    if seq != want_seq:
        bad += 1
        print("BAD phase sequence; want\n" + " ".join(f"{i}:{p[0]}" for i, p in enumerate(want_seq)))
    print("caption:", dr.log[0]["caption"])
    print("release:", dr.current.release, "| nod chunks:", dr.log[-1]["chunks"])
    # acted clothing change: old outfit while acting, new outfit afterwards
    da = d.Director(d.CharacterText.from_package(CHAR, SCENE), act_changes=True, release=True)
    da.send("wearing a red leather jacket", 0)
    p0, ph0 = da.prompt(0)
    p6, ph6 = da.prompt(6)
    p9, ph9 = da.prompt(9)
    ok = ("mustard" in p0 and "puts on a red leather jacket" in p0 and ph0 == "action" and ph6 == "release"
          and "wearing a red leather jacket over a mustard-yellow sweater" in p9 and ph9 == "neutral")
    bad += not ok
    print(("ok " if ok else "BAD") + f" act: {ph0} / {ph6} / {ph9}\n    {p0}\n    {p9}")
    da.send("in a sunny park", 10)  # scenes are not acted: the morph took, the act did not (p4d_chg)
    p10, ph10 = da.prompt(10)
    ok = "in a sunny park" in p10 and "looks around" not in p10 and ph10 == "neutral"
    bad += not ok
    print(("ok " if ok else "BAD") + f" scene morph: {p10}")
    da.send("wearing a long wool coat", 12)
    p20 = da.prompt(20)[0]
    ok = "wearing a long wool coat over a mustard-yellow sweater" in p20
    bad += not ok
    print(("ok " if ok else "BAD") + f" coat over the innermost layer: {p20[:190]}")
    da.send("wearing a blue denim shirt", 22)
    p22 = da.prompt(22)[0]
    p30 = da.prompt(30)[0]
    ok = ("wearing" not in p22 and "puts on a blue denim shirt" in p22
          and "wearing a blue denim shirt," in p30 and "over" not in p30.split("wearing", 1)[1].split(",")[0])
    bad += not ok
    print(("ok " if ok else "BAD") + f" a shirt replaces (acted with no outfit text): {p22[:140]} | {p30[:120]}")
    da.send("put on sunglasses", 32)
    p40 = da.prompt(40)[0]
    ok = "wearing a blue denim shirt and sunglasses" in p40
    bad += not ok
    print(("ok " if ok else "BAD") + f" an accessory is added: {p40[:150]}")
    print("FAILED" if bad else "all ok")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
