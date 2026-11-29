"""Template (teeth), and Donor likeness for paired details: no host, no GPU.

    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import donor as D  # noqa: E402
from anatomy_fix import job as J  # noqa: E402
from anatomy_fix import teeth as T  # noqa: E402
from anatomy_fix import web  # noqa: E402
from anatomy_fix.common import polygon_mask  # noqa: E402

SKIN = (230, 190, 170)
MOUTH = T.Mouth([100, 120], [200, 120], [150, 112], [150, 140], top=0.5)


def face():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = SKIN
    return img


class TeethTest(unittest.TestCase):
    def test_draws_inside_its_area_only(self):
        img = face()
        out = T.draw(img, [MOUTH])
        changed = np.abs(out.astype(int) - img.astype(int)).max(axis=2) > 0
        self.assertTrue(changed[118, 150])
        self.assertFalse((changed & ~T.area(img.shape, [MOUTH])).any())
        # The teeth along the upper lip are light, the inside below them dark.
        self.assertGreater(out[115, 150].mean(), 200)
        self.assertLess(out[136, 150].mean(), 120)

    def test_gaps_mark_single_teeth(self):
        img = face()
        band = T.draw(img, [MOUTH])
        single = T.draw(img, [T.Mouth(MOUTH.left, MOUTH.right, MOUTH.upper, MOUTH.lower, top=0.5, gaps=6)])
        row = slice(130, 170)
        self.assertGreater(np.std(single[115, row].astype(float)), np.std(band[115, row].astype(float)))

    def test_job_with_a_mouth(self):
        built = J.build(face(), {"mouths": [{"left": [100, 120], "right": [200, 120], "upper": [150, 112],
                                             "lower": [150, 140]}]})
        self.assertEqual([p.role for p in built.plan()], ["subject"])
        self.assertIsNone(built.counting(face()))

    def test_clean_job_keeps_mouths(self):
        job = web.clean_job({"mouths": [{"left": [1, 1], "right": [40, 1], "upper": [20, 0], "lower": [20, 9],
                                         "gaps": 99}, {"left": [1, 1], "right": [1, 1], "upper": [1, 1],
                                                       "lower": [1, 1]}]})
        self.assertEqual(len(job["mouths"]), 1)
        self.assertEqual(job["mouths"][0]["gaps"], web.LIMITS["gaps"][1])


def buttons(second_color=(30, 30, 30)):
    """A coat with two buttons: one round and dark, the other as given."""
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = (60, 90, 140)
    cv2.circle(img, (60, 60), 12, (30, 30, 30), -1)
    cv2.circle(img, (60, 60), 4, (200, 200, 200), -1)
    cv2.circle(img, (140, 140), 12, second_color, -1)
    return img


SOURCE = [[44, 44], [76, 44], [76, 76], [44, 76]]
FROM = [[60, 44], [60, 76]]
TO = [[140, 124], [140, 156]]


class LikenessTest(unittest.TestCase):
    def test_a_copy_is_alike_and_a_stranger_is_not(self):
        img = buttons()
        mask = polygon_mask(img.shape, SOURCE)
        copied, _ = D.place(img, mask, FROM, TO, match=0.0, feather=0.5)
        self.assertLess(D.unlikeness(copied, mask, FROM, TO), 0.1)
        self.assertGreater(D.unlikeness(img, mask, FROM, TO), 0.4)

    def test_run_ranks_donor_variants_by_likeness(self):
        img = buttons()
        job = {"donors": [{"source": SOURCE, "from": FROM, "to": TO, "mirror": False}]}
        built = J.build(img, job)
        self.assertEqual(built.counting(img)["kind"], "likeness")
        good = built.draft

        def inpaint(image, area, prompt, negative, strength, seed):
            return good if seed == 6 else img  # seed 5 loses the copy

        variants = J.run(img, built, inpaint, count=2, seed=5)
        self.assertEqual([v.seed for v in variants], [6, 5])
        self.assertLess(variants[0].asymmetry, variants[1].asymmetry)


if __name__ == "__main__":
    unittest.main()
