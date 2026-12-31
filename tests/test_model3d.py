"""3D: the hand and the foot, posed, rendered, and taken into a job. No host, no GPU.

    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import guide as G  # noqa: E402
from anatomy_fix import job as J  # noqa: E402
from anatomy_fix import model3d as M  # noqa: E402
from anatomy_fix import web  # noqa: E402

SHAPE = (380, 300, 3)
LINE = [[150, 330], [150, 40]]


def hand(pose="open", **kw):
    return M.hand_from_dict(dict({"kind": "hand", "line": LINE, "pose": pose}, **kw))


class ModelTest(unittest.TestCase):
    def test_open_hand_spans_its_line(self):
        r = M.render(SHAPE, [hand()])
        ys = np.nonzero(r["silhouette"].any(axis=1))[0]
        self.assertLess(ys.min(), 50, "the middle finger reaches the end of the line")
        self.assertTrue(r["silhouette"][250, 150], "the palm is under the line")

    def test_a_fist_is_shorter_than_an_open_hand(self):
        open_top = np.nonzero(M.render(SHAPE, [hand()])["silhouette"].any(axis=1))[0].min()
        fist_top = np.nonzero(M.render(SHAPE, [hand("fist")])["silhouette"].any(axis=1))[0].min()
        self.assertGreater(fist_top, open_top + 60)

    def test_curled_fingers_come_towards_the_viewer(self):
        r = M.render(SHAPE, [hand("fist")])
        z, inside = r["z"], r["silhouette"]
        palm = float(z[250, 150])
        self.assertGreater(float(z[inside].max()), palm + 5)

    def test_thumb_side(self):
        left = M.render(SHAPE, [hand(thumb="left")])["silhouette"]
        right = M.render(SHAPE, [hand(thumb="right")])["silhouette"]
        # The open thumb reaches far to one side of the line, and the other way when mirrored.
        self.assertGreater(left[:, :100].sum(), left[:, 200:].sum())
        self.assertGreater(right[:, 200:].sum(), right[:, :100].sum())

    def test_joints_are_21_points_for_a_hand_and_none_for_a_foot(self):
        self.assertEqual(len(hand().joints()), 21)
        foot = M.hand_from_dict({"kind": "foot", "line": LINE, "pose": "flat"})
        self.assertIsNone(foot.joints())
        self.assertTrue(M.render(SHAPE, [foot])["silhouette"].any())

    def test_depth_and_edges(self):
        r = M.render(SHAPE, [hand()])
        d = M.depth_image(r)
        self.assertEqual(int(d[5, 5, 0]), 0)
        self.assertGreater(int(d[250, 150, 0]), 80)
        e = M.edges(r, hand().width())
        self.assertTrue(e.any())
        self.assertFalse(e[250, 150], "no line in the middle of the palm")


class ModelJobTest(unittest.TestCase):
    def picture(self):
        img = np.zeros(SHAPE, np.uint8)
        img[:] = (120, 150, 190)
        img[300:, 120:180] = (225, 185, 165)  # an arm coming in from below
        return img

    def test_draft_paints_the_model_and_plans_a_pass(self):
        img = self.picture()
        job = {"models": [{"kind": "hand", "line": LINE, "pose": "point"}],
               "guide": {"kind": "skeleton", "weight": 0.6, "end": 0.6, "model": "union"}}
        built = J.build(img, job)
        self.assertFalse(np.array_equal(built.draft[250, 150], img[250, 150]))
        plan = built.plan()
        self.assertEqual([p.role for p in plan], ["subject"])
        self.assertEqual(plan[0].guide.kind, "skeleton")
        self.assertIsNone(built.counting(img))

    def test_with_a_mask_the_hand_and_the_rest_are_one_pass(self):
        img = self.picture()
        job = {"mask": [{"points": [[60, 150], [240, 150]], "width": 150}],
               "models": [{"kind": "hand", "line": LINE, "pose": "fist"}]}
        built = J.build(img, job)
        self.assertEqual([p.role for p in built.plan()], ["whole"])
        self.assertTrue(built.erased.any())

    def test_the_place_around_a_figure_has_a_strength_of_its_own(self):
        # A whole old hand painted over left a flat blot behind the new one: the room around a drawn part had
        # the low strength of taking a thing away, and what reached it came from the soft edge of the part.
        img = self.picture()
        mask = [{"points": [[60, 150], [240, 150]], "width": 150}]
        finger = {"points": [[150, 250], [150, 120]], "width": 20}
        for part in ({"models": [{"kind": "hand", "line": LINE, "pose": "fist"}]}, {"bones": [finger]}):
            self.assertEqual(J.build(img, dict(part, mask=mask)).plan()[0].strength, 0.6)
            part["levels"] = {"behind": 0.35, "drawn": 0.8}
            self.assertEqual(J.build(img, dict(part, mask=mask)).plan()[0].strength, 0.35)
        copy = {"source": [[20, 20], [60, 20], [60, 60]], "from": [[20, 60], [60, 20]], "to": [[140, 170], [170, 140]]}
        for given in ({"donors": [copy]}, {"paint": "erase"}):
            self.assertEqual(J.build(img, dict(given, mask=mask, levels={"copy": 0.8})).plan()[0].strength, 0.3)

    def test_the_skin_is_taken_from_under_the_paint_when_the_wrist_is_painted_over_too(self):
        # Beside the paint lie the sleeve and the background: the hand came out in their color.
        img = np.full((320, 300, 3), (60, 120, 60), np.uint8)
        img[60:, 120:180] = (214, 160, 128)
        img[270:, 60:240] = (200, 210, 220)
        painted = np.zeros((320, 300), bool)
        painted[40:272, 90:210] = True
        out, rendered = M.draft(img, [M.Model("hand", [[150, 260], [150, 90]])], painted)
        shown = out[rendered["silhouette"]].astype(float).mean(axis=0)
        self.assertGreater(shown[0], shown[1] + 20, "skin, not the green around it")

    def test_guides_offered(self):
        self.assertEqual(G.available(models=[hand()]), ["depth", "skeleton", "outline"])
        foot = M.hand_from_dict({"kind": "foot", "line": LINE})
        self.assertEqual(G.available(models=[foot]), ["depth", "outline"])

    def test_clean_job_models(self):
        job = web.clean_job({"models": [{"kind": "hand", "line": LINE, "curl": [2, -1, "x"], "yaw": 500},
                                        {"kind": "hand", "line": [[1, 1], [1, 1]]}]})
        self.assertEqual(len(job["models"]), 1)
        self.assertEqual(job["models"][0]["curl"], [1.0, 0.0, 0.0])
        self.assertEqual(job["models"][0]["yaw"], 80.0)


def tips(kind, thumb, spread):
    """The tips across the line, from the thumb's side to the little finger's."""
    model = M.Model(kind, [[300, 500], [300, 100]], thumb, None, spread)
    ends = {}
    for _a, b, _ra, _rb, part in model.parts():
        if part.startswith("finger") or part.startswith("toe"):
            ends[part] = b[0]
    side = 1.0 if thumb == "left" else -1.0
    return [side * ends[name] for name in sorted(ends)]


class SpreadTest(unittest.TestCase):
    def test_spread_opens_the_fingers_and_the_toes(self):
        for kind in ("hand", "foot"):
            for thumb in ("left", "right"):
                closed, usual, wide = (tips(kind, thumb, spread) for spread in (0.0, 1.0, 1.8))
                for before, after in ((closed, usual), (usual, wide)):
                    self.assertTrue(np.all(np.diff(after) > np.diff(before)), "%s, thumb %s: every gap grows" % (kind, thumb))
                self.assertTrue(np.all(np.diff(wide) > 0), "no finger crosses another")


if __name__ == "__main__":
    unittest.main()
