"""Template (eye), gaze and symmetry on a synthetic face: no host, no GPU.

    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import eye as E  # noqa: E402
from anatomy_fix import job as J  # noqa: E402
from anatomy_fix import web  # noqa: E402

SKIN = (235, 200, 180)
COLORS = {"sclera": (240, 240, 245), "iris": (60, 110, 160), "pupil": (20, 20, 30), "lash": (30, 20, 20)}


def face():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = SKIN
    return img


# Two eyes of a face seen from the front: the inner corners by the nose, in the middle.
LEFT = E.Eye([125, 100], [65, 100], [95, 100], 13)
RIGHT = E.Eye([175, 100], [235, 100], [205, 100], 13)


def pair(right_iris=None, right_radius=13):
    right = RIGHT if right_iris is None else E.Eye(RIGHT.inner, RIGHT.outer, right_iris, right_radius)
    return E.draw(face(), [LEFT, right], COLORS), right


class EyeTest(unittest.TestCase):
    def test_draws_inside_its_area_only(self):
        img = face()
        out = E.draw(img, [LEFT], COLORS)
        changed = np.abs(out.astype(int) - img.astype(int)).max(axis=2) > 0
        self.assertTrue(changed[100, 95], "the iris is drawn")
        self.assertFalse((changed & ~E.area(img.shape, [LEFT])).any(), "nothing outside the eye's area")
        self.assertLess(np.abs(out[100, 95].astype(int) - COLORS["pupil"]).max(), 40)

    def test_colors_come_from_a_healthy_eye(self):
        drawn, _ = pair()
        got = E.colors_of(drawn, RIGHT)
        self.assertLess(np.abs(np.array(got["iris"]) - COLORS["iris"]).max(), 60)
        self.assertGreater(np.mean(got["sclera"]), 200)
        self.assertLess(np.mean(got["pupil"]), 70)

    def test_gaze_moves_both_irises_alike_and_stays_inside(self):
        moved = E.gaze([LEFT, RIGHT], 0.5, 0)
        np.testing.assert_allclose(moved[0].iris - LEFT.iris, [6.5, 0], atol=1e-6)
        np.testing.assert_allclose(moved[1].iris - RIGHT.iris, [6.5, 0], atol=1e-6)
        far = E.gaze([LEFT], 5, 5)[0]
        u, v = far.local(far.iris)
        self.assertLessEqual(u, 60 - 0.6 * 13 + 1e-6)
        self.assertLessEqual(abs(v - LEFT.local(LEFT.iris)[1]), 0.5 * 13 + 1e-6)

    def test_symmetry_tells_twins_from_strangers(self):
        twins, right = pair()
        strangers, right_off = pair(right_iris=[225, 100], right_radius=7)
        # Twins are not quite 0: the two mirrored frames never meet to the pixel.
        self.assertLess(E.asymmetry(twins, LEFT, right), 0.2)
        self.assertGreater(E.asymmetry(strangers, LEFT, right_off), 5 * E.asymmetry(twins, LEFT, right))


class EyeJobTest(unittest.TestCase):
    def eyes_job(self, gaze=(0, 0)):
        def item(eye, redraw):
            return {"inner": eye.inner.tolist(), "outer": eye.outer.tolist(), "iris": eye.iris.tolist(),
                    "radius": eye.radius, "redraw": redraw}
        return {"eyes": [item(LEFT, True), item(RIGHT, False)], "gaze": list(gaze)}

    def test_build_redraws_one_eye_in_the_others_colors(self):
        img, _ = pair(right_iris=[225, 100], right_radius=7)
        built = J.build(img, self.eyes_job())
        self.assertEqual([p.role for p in built.plan()], ["subject"])
        self.assertEqual(built.counting(img)["kind"], "symmetry")
        # The left eye now has the right eye's iris color in it.
        left_iris = built.draft[100, 95 - 9]
        self.assertFalse(np.array_equal(left_iris, img[100, 95 - 9]))

    def test_gaze_in_the_job(self):
        built = J.build(pair()[0], self.eyes_job(gaze=(0.5, 0)))
        redrawn = built.eyes[0]
        np.testing.assert_allclose(redrawn.iris - LEFT.iris, [6.5, 0], atol=1e-6)

    def test_run_ranks_by_symmetry(self):
        good, _ = pair()
        bad, _ = pair(right_iris=[225, 100], right_radius=7)
        built = J.build(good, self.eyes_job())

        def inpaint(image, area, prompt, negative, strength, seed):
            return good if seed == 2 else bad

        variants = J.run(good, built, inpaint, count=2, seed=1)
        self.assertEqual([v.seed for v in variants], [2, 1])
        self.assertLess(variants[0].asymmetry, variants[1].asymmetry)
        self.assertIsNone(variants[0].tips)

    def test_clean_job_keeps_eyes(self):
        job = web.clean_job({"eyes": [{"inner": [1, 2], "outer": [30, 2], "iris": [15, 2], "radius": 5,
                                       "redraw": False},
                                      {"inner": [1, 2], "outer": [1, 2], "iris": [1, 2], "radius": 5},
                                      {"inner": "x"}],
                             "gaze": [9, "a"]})
        self.assertEqual(len(job["eyes"]), 1)
        self.assertFalse(job["eyes"][0]["redraw"])
        self.assertEqual(job["gaze"], [web.LIMITS["gaze"][1], 0.0])


if __name__ == "__main__":
    unittest.main()
