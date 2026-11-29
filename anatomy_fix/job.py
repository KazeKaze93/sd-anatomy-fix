"""Everything the user set up in the editor, turned into what the model pass needs.

The editor sends a plain description (a dict, as JSON):

    {
      "mask":    [{"points": [[x, y], ...], "width": 30, "erase": false}, ...],
      "bones":   [{"points": [[x, y], ...], "width": 22, "preset": "finger"}, ...],
      "creases": [{"points": [[x, y], ...], "width": 22}, ...],
      "donors":  [{"source": [[x, y], ...], "from": [[x, y], [x, y]],
                   "to": [[x, y], [x, y]], "mirror": false}, ...],
      "look":    {"outline": 0, "shading": 0.6, "surface": 0.5, "depth": 0.5, "color": null},
      "levels":  {"drawn": 0.5, "erased": 0.9, "split": 0.45, "copy": 0.35, "edge": 0.55}
    }

mask     brush strokes over the bad area; an "erase" stroke takes a part away again
bones    strokes from base to tip; the fingers are drawn along them
creases  dividing lines over fused fingers
donors   a good fragment outlined as a polygon ("source"), carried from the line "from"
         onto the line "to"

`build` gives the draft, the strength map, what was erased, and what Variants needs to
count tips. It is all the host needs; nothing here knows about the host.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import bones as B
from . import donor as D
from . import passes as P
from . import split as SP
from . import variants as V
from .common import polygon_mask
from .erase import erase

LEVELS = {"drawn": 0.5, "erased": 0.9, "split": 0.45, "copy": 0.35, "edge": 0.55}
LOOK = {"outline": 0.0, "shading": 0.6, "surface": 0.5, "depth": 0.5, "color": None}


def paint_mask(shape, strokes):
    # type: (Tuple[int, ...], Sequence[Dict]) -> np.ndarray
    """A bool mask from brush strokes, in order: a stroke with "erase" takes away."""
    canvas = np.zeros(shape[:2], np.uint8)
    for stroke in strokes or []:
        pts = np.round(np.asarray(stroke.get("points") or [], np.float64).reshape(-1, 2)).astype(np.int32)
        if not len(pts):
            continue
        width = int(max(1, round(float(stroke.get("width", 20)))))
        value = 0 if stroke.get("erase") else 1
        if len(pts) == 1:
            cv2.circle(canvas, tuple(int(v) for v in pts[0]), max(1, width // 2), value, -1, cv2.LINE_8)
        else:
            cv2.polylines(canvas, [pts], False, value, width, cv2.LINE_8)
            for p in (pts[0], pts[-1]):
                cv2.circle(canvas, tuple(int(v) for v in p), max(1, width // 2), value, -1, cv2.LINE_8)
    return canvas > 0


class Built(object):
    """What `build` gives.

    draft     RGB uint8: the picture with every tool applied, as the model gets it
    levels    float32 0..1: how strongly the model may repaint each pixel
    erased    bool: what was painted over (it gets a background pass first)
    mask      bool: the user's brushed area
    bones     the Bone objects (for counting tips)
    skin      the hand's color, or None without bones
    width     the median finger width, or None without bones
    """

    def __init__(self, draft, levels, erased, mask, bones, skin, width):
        self.draft = draft
        self.levels = levels
        self.erased = erased
        self.mask = mask
        self.bones = bones
        self.skin = skin
        self.width = width

    def plan(self):
        return P.plan(self.levels, self.erased)

    def counting(self, source):
        # type: (np.ndarray) -> Optional[Dict]
        """What Variants needs to rank results by tip count, or None when there are no
        bones to say how many tips there should be."""
        if not self.bones:
            return None
        area = V.area_for(source.shape, self.bones, self.mask if self.mask.any() else None)
        return {
            "area": area,
            "skin": self.skin,
            "width": self.width,
            "expected": V.expected_tips(self.bones, area),
            "anchors": [b.points[0] for b in self.bones],
            "background": V.background_colors(source, area, self.skin, self.width),
        }


class Variant(object):
    """One result of a run: the image, its seed, and the tip count when there was one."""

    def __init__(self, image, seed, tips=None, score=0.0):
        self.image = image
        self.seed = seed
        self.tips = tips
        self.score = score


def run(source, built, inpaint, count=4, seed=1, prompt="", background="", negative="", stop=None):
    """Run the planned passes `count` times, with seeds seed, seed + 1, ...

    inpaint(image, area, prompt, negative, strength, seed) -> image is the host's masked
    inpaint: RGB uint8 in, RGB uint8 out, `area` a bool mask, "only masked" done by the
    host or with passes.crop / passes.paste. One pass's result is the next pass's input.
    `background` is the prompt of a background pass (what lies behind the erased place);
    empty takes the main prompt with hands kept out by the negative.
    stop() -> bool is asked between variants, to end a run early.

    Returns the variants, best tip count first; without bones, in seed order.
    """
    plan = built.plan()
    counting = built.counting(source)
    out = []  # type: List[Variant]
    for n in range(int(count)):
        if stop is not None and stop():
            break
        image = built.draft
        this_seed = int(seed) + n
        for one in plan:
            text = (background or prompt) if one.role == "background" else prompt
            image = inpaint(image, one.area, text, P.negative_for(one, negative), one.strength, this_seed)
        variant = Variant(image, this_seed)
        if counting is not None:
            found, _ = V.tips(image, counting["area"], counting["skin"], counting["width"],
                              background=counting["background"], anchors=counting["anchors"])
            variant.tips = len(found)
            variant.score = V.score(len(found), counting["expected"])
        out.append(variant)
    return sorted(out, key=lambda v: (v.score, v.seed))


def _bones(job):
    out = []
    for item in job.get("bones") or []:
        pts = item.get("points") or []
        if len(pts) < 2:
            continue
        out.append(B.Bone(pts, float(item.get("width", 20)), item.get("taper"), item.get("preset", "finger")))
    return out


def _creases(job):
    return [SP.Crease(c["points"], float(c.get("width", 20))) for c in job.get("creases") or []
            if len(c.get("points") or []) >= 2]


def build(rgb, job):
    # type: (np.ndarray, Dict) -> Built
    look = dict(LOOK)
    look.update(job.get("look") or {})
    levels_of = dict(LEVELS)
    levels_of.update(job.get("levels") or {})
    color = tuple(int(v) for v in look["color"]) if look.get("color") else None

    shape = rgb.shape
    mask = paint_mask(shape, job.get("mask"))
    bones = _bones(job)
    creases = _creases(job)
    maps = []  # type: List[np.ndarray]
    image = rgb
    skin = None
    width = None

    if bones:
        skin = tuple(int(v) for v in (color or B.hand_color(rgb, bones, mask if mask.any() else None)))
        width = float(np.median([b.width for b in bones]))
        image = B.draft(rgb, bones, mask if mask.any() else None, color=skin, outline=float(look["outline"]),
                        shading=float(look["shading"]), surface=float(look["surface"]))
        maps.append(B.strength_map(shape, bones, mask if mask.any() else None, levels_of["drawn"],
                                   levels_of["erased"]))
        erased = B.erased_area(shape, bones, mask if mask.any() else None)
    elif mask.any():
        # Erase alone: the brushed area is painted over and handed to a background pass.
        image = erase(rgb, mask)
        level = np.zeros(shape[:2], np.float32)
        level[mask] = levels_of["erased"]
        maps.append(level)
        erased = mask.copy()
    else:
        erased = np.zeros(shape[:2], bool)

    for item in job.get("donors") or []:
        source = item.get("source") or []
        if len(source) < 3 or len(item.get("from") or []) < 2 or len(item.get("to") or []) < 2:
            continue
        image, alpha = D.place(image, polygon_mask(shape, source), item["from"], item["to"],
                               bool(item.get("mirror")), source_image=rgb)
        maps.append(D.strength_map(alpha, levels_of["copy"], levels_of["edge"]))
        erased &= alpha < 0.1  # a copy is the subject, not background

    if creases:
        image = SP.split(image, creases, depth=float(look["depth"]), outline=float(look["outline"]), skin=skin)
        maps.append(SP.strength_map(shape, creases, levels_of["split"]))
        for crease in creases:
            erased &= ~SP.area(shape, crease, 0.6)

    levels = P.combine(*maps) if maps else np.zeros(shape[:2], np.float32)
    return Built(image, levels, erased, mask, bones, skin, width)
