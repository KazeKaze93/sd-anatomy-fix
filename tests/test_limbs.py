"""Bones (limb) and Erase (large): no host, no GPU.

    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import bones as B  # noqa: E402
from anatomy_fix import job as J  # noqa: E402
from anatomy_fix import web  # noqa: E402

SKY = (120, 150, 190)
SLEEVE = (40, 45, 60)


def scene():
    img = np.zeros((400, 500, 3), np.uint8)
    img[:] = SKY
    cv2.rectangle(img, (200, 40), (300, 160), SLEEVE, -1)
    return img


ARM = [[250, 120], [340, 220], [450, 140]]


class LimbTest(unittest.TestCase):
    def test_wider_at_the_joint_than_just_before_it(self):
        bone = B.Bone(ARM, 60, preset="limb")
        plain = B.Bone(ARM, 60, taper=bone.taper, preset="finger")
        self.assertGreater(bone.joint, 0)
        # A point on the outer side of the bend, just past the plain bone's edge.
        xs, ys = np.array([[340.0 + 28.0]]), np.array([[220.0 + 8.0]])
        d_limb, _, _ = B._shape(bone, xs, ys)
        d_plain, _, _ = B._shape(plain, xs, ys)
        self.assertGreater(float(d_limb[0, 0]), float(d_plain[0, 0]))

    def test_drawn_in_the_given_color(self):
        img = scene()
        out = B.draft(img, [B.Bone(ARM, 60, preset="limb")], None, color=SLEEVE, shading=0, surface=0)
        self.assertLess(np.abs(out[180, 300].astype(int) - SLEEVE).max(), 10)

    def test_no_tip_count_for_limbs(self):
        built = J.build(scene(), {"bones": [{"points": ARM, "width": 60, "preset": "limb"}],
                                  "look": {"color": list(SLEEVE)}})
        self.assertIsNone(built.counting(scene()))
        self.assertEqual([p.role for p in built.plan()], ["subject"])

    def test_clean_job_keeps_the_limb_preset(self):
        job = web.clean_job({"bones": [{"points": ARM, "width": 60, "preset": "limb"}]})
        self.assertEqual(job["bones"][0]["preset"], "limb")


class LargeEraseTest(unittest.TestCase):
    def test_a_large_area_gets_one_full_background_pass(self):
        img = scene()
        built = J.build(img, {"mask": [{"points": [[250, 100], [250, 300]], "width": 120}],
                              "levels": {"erased": 1.0}})
        plan = built.plan()
        self.assertEqual([p.role for p in plan], ["background"])
        self.assertAlmostEqual(plan[0].strength, 1.0)
        # The painted place is painted over before the pass: no sleeve left in it.
        self.assertGreater(int(built.draft[150, 250].astype(int).sum()), int(np.array(SLEEVE).sum()) + 100)


if __name__ == "__main__":
    unittest.main()
