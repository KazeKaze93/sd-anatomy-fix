"""Guide: depth, skeleton and outline from the same marks, and how they reach the pass.

    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import guide as G  # noqa: E402
from anatomy_fix import job as J  # noqa: E402
from anatomy_fix import passes  # noqa: E402
from anatomy_fix import web  # noqa: E402
from test_core import hand_bones, scene  # noqa: E402


def job(kind):
    return {
        "mask": [{"points": [[150, 75], [150, 130]], "width": 100}],
        "bones": [{"points": b.points.tolist(), "width": b.width} for b in hand_bones()],
        "guide": {"kind": kind, "weight": 0.7, "end": 0.5, "model": "union_promax"},
    }


class RenderTest(unittest.TestCase):
    def test_depth_is_bright_on_the_fingers_and_dark_away(self):
        img = scene()
        bones = hand_bones()
        d = G.render("depth", img.shape, bones)
        mid = np.round(bones[2].points.mean(axis=0)).astype(int)
        self.assertGreater(int(d[mid[1], mid[0], 0]), 200)
        self.assertEqual(int(d[5, 5, 0]), 0)
        self.assertEqual(d.shape, img.shape)

    def test_depth_puts_the_hand_under_the_fingers(self):
        img = scene()
        bones = hand_bones()
        hand = G.hand_mask(img, bones)
        self.assertTrue(hand[250, 150], "the palm of the scene is found")
        d = G.render("depth", img.shape, bones, hand=hand)
        self.assertGreater(int(d[250, 150, 0]), 90)
        self.assertLess(int(d[250, 150, 0]), 160)

    def test_skeleton_is_colored_lines(self):
        s = G.render("skeleton", scene().shape, hand_bones())
        drawn = s.reshape(-1, 3)[s.reshape(-1, 3).max(axis=1) > 0]
        self.assertGreater(len(np.unique(drawn // 64, axis=0)), 4, "several colors, one per bone")

    def test_outline_keeps_out_of_the_worked_area(self):
        img = scene()
        keep = np.zeros(img.shape[:2], bool)
        keep[:, :] = True
        o = G.render("outline", img.shape, hand_bones(), picture=img, keep=keep)
        # The palm's edge lies in `keep`: it is not traced, the fingers' edges are.
        self.assertEqual(int(o[250, 95, 0]), 0)
        self.assertGreater(int(o.max()), 0)
        traced = G.render("outline", img.shape, hand_bones(), picture=img, keep=None)
        self.assertGreater(int((traced > 0).sum()), int((o > 0).sum()))

    def test_nothing_to_draw(self):
        self.assertIsNone(G.render("skeleton", scene().shape))
        self.assertIsNone(G.render("outline", scene().shape))
        self.assertEqual(G.available(), [])
        self.assertEqual(G.available(bones=[1]), ["depth", "skeleton", "outline"])


class GuideJobTest(unittest.TestCase):
    def test_the_guide_goes_to_the_subject_pass_only(self):
        built = J.build(scene(), job("depth"))
        plan = built.plan()
        self.assertEqual([p.role for p in plan], ["background", "subject"])
        self.assertIsNone(plan[0].guide)
        self.assertEqual(plan[1].guide.kind, "depth")
        self.assertAlmostEqual(plan[1].guide.weight, 0.7)
        self.assertEqual(plan[1].guide.model, "union_promax")

    def test_run_hands_the_guide_to_the_host(self):
        img = scene()
        built = J.build(img, job("skeleton"))
        seen = []

        def inpaint(image, area, prompt, negative, strength, seed, guide=None):
            seen.append(None if guide is None else guide.kind)
            return image

        J.run(img, built, inpaint, count=1, seed=1)
        self.assertEqual(seen, [None, "skeleton"])

    def test_no_guide_without_a_kind(self):
        built = J.build(scene(), dict(job("depth"), guide=None))
        self.assertTrue(all(p.guide is None for p in built.plan()))

    def test_clean_job_guide(self):
        cleaned = web.clean_job({"guide": {"kind": "depth", "weight": 9, "end": 0, "model": "m"}})
        self.assertEqual(cleaned["guide"]["weight"], web.LIMITS["guide_weight"][1])
        self.assertEqual(cleaned["guide"]["end"], web.LIMITS["guide_end"][0])
        self.assertNotIn("guide", web.clean_job({"guide": {"kind": "x-ray"}}))


class GuideEndTest(unittest.TestCase):
    """ComfyUI counts a guide's end from pure noise; a pass over a picture starts further on."""

    @staticmethod
    def measure(percent):
        return 14.6 * (1.0 - percent) ** 3

    def test_a_guide_acts_on_its_share_of_the_steps_whatever_the_strength(self):
        for strength in (0.3, 0.5, 0.9, 1.0):
            start = self.measure(1.0 - strength)
            sigmas = [start * (1.0 - n / 10.0) for n in range(11)]
            for end, steps in ((0.6, 6), (0.05, 1), (0.3, 3)):
                off = self.measure(passes.guide_end(end, strength, self.measure, sigmas))
                self.assertEqual(sum(1 for sigma in sigmas[:-1] if sigma >= off), steps, (strength, end))
            self.assertEqual(passes.guide_end(1.0, strength, self.measure, sigmas), 1.0)

    def test_without_the_steps_it_is_counted_from_the_strength(self):
        self.assertAlmostEqual(passes.guide_end(0.6, 0.5), 0.8)
        self.assertAlmostEqual(passes.guide_end(0.6, 1.0), 0.6)


class WebUIGuideEndTest(unittest.TestCase):
    """Forge and reForge count a guide's end from pure noise too: the script hands them the end
    among the steps of the pass."""

    def test_the_guide_lasts_its_share_of_the_pass(self):
        import ast
        from types import SimpleNamespace as Bag
        from anatomy_fix import passes
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "anatomy_fix_script.py")
        with open(path, encoding="utf-8") as file:
            tree = ast.parse(file.read())
        body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "guide_end"]
        common = Bag(setup_img2img_steps=lambda p: (p.steps, int(p.denoising_strength * p.steps)))
        names = {"P": passes, "sd_samplers_common": common}
        exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), names)

        def measure(percent):  # noise falling faster than the steps
            return 14.6 * (1.0 - percent) ** 2

        steps = 20
        sigmas = [14.6 * (1.0 - n / steps) ** 7 for n in range(steps + 1)]
        unet = Bag(get_model_object=lambda name: Bag(percent_to_sigma=measure))
        p = Bag(denoising_strength=0.5, steps=steps, sd_model=Bag(forge_objects=Bag(unet=unet)),
                sampler=Bag(get_sigmas=lambda p, steps: sigmas))
        ran = sigmas[steps - 10 - 1:-1]  # the steps this pass runs
        self.assertEqual([sigma for sigma in ran if sigma > measure(0.6)], [], "handed over as it was, it never acts")
        acts = [sigma for sigma in ran if sigma > measure(names["guide_end"](p, 0.6))]
        self.assertEqual(len(acts), round(0.6 * len(ran)))
        # A host that cannot say its noise: counted from the strength.
        self.assertAlmostEqual(names["guide_end"](Bag(denoising_strength=0.5), 0.6), 0.8)


if __name__ == "__main__":
    unittest.main()
