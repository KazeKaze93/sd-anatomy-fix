"""Core checks on synthetic pictures: no host, no GPU.

    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import bones as B  # noqa: E402
from anatomy_fix import donor as D  # noqa: E402
from anatomy_fix import erase as E  # noqa: E402
from anatomy_fix import web  # noqa: E402
from anatomy_fix import job as J  # noqa: E402
from anatomy_fix import passes as P  # noqa: E402
from anatomy_fix import split as SP  # noqa: E402
from anatomy_fix import variants as V  # noqa: E402
from anatomy_fix.common import polygon_mask  # noqa: E402
from anatomy_fix.fan import fan  # noqa: E402

SKY = (110, 150, 200)
SKIN = (230, 185, 160)


def scene():
    """A palm (an ellipse of skin) on a plain sky, 320 x 300."""
    img = np.zeros((320, 300, 3), np.uint8)
    img[:] = SKY
    cv2.ellipse(img, (150, 250), (55, 65), 0, 0, 360, SKIN, -1)
    return img


def hand_bones():
    return fan([[150, 310], [150, 60]], "hand", "left")


class EraseTest(unittest.TestCase):
    def test_fills_with_surroundings(self):
        img = np.zeros((100, 100, 3), np.uint8)
        img[:] = SKY
        cv2.circle(img, (50, 50), 8, (20, 20, 20), -1)
        mask = np.zeros((100, 100), bool)
        cv2.circle(mask.view(np.uint8), (50, 50), 11, 1, -1)
        out = E.erase(img, mask)
        self.assertLess(np.abs(out[mask].astype(int) - SKY).max(), 3)
        self.assertTrue((out[~mask] == img[~mask]).all(), "nothing outside the mask changes")

    def test_avoided_color_stays_out(self):
        img = np.zeros((100, 100, 3), np.uint8)
        img[:] = SKY
        img[:, :45] = SKIN  # skin on the left of the hole, sky on the right
        mask = np.zeros((100, 100), bool)
        mask[40:60, 40:60] = True
        out = E.erase(img, mask, 12, avoid=SKIN)
        self.assertLess(np.abs(out[mask].astype(int) - SKY).max(), 3)


class BonesTest(unittest.TestCase):
    def test_draft_draws_skin_where_strokes_are(self):
        img = scene()
        bones = hand_bones()
        out = B.draft(img, bones)
        tip = np.round(bones[2].points[-1] - (bones[2].points[-1] - bones[2].points[0]) * 0.1).astype(int)
        self.assertLess(np.abs(out[tip[1], tip[0]].astype(int) - SKIN).max(), 60)
        self.assertTrue((img[tip[1], tip[0]] == SKY).all())

    def test_hand_color_outvotes_background(self):
        img = scene()
        color = B.hand_color(img, hand_bones())
        self.assertLess(np.abs(np.array(color) - SKIN).max(), 25)

    def test_strength_map_levels(self):
        img = scene()
        bones = hand_bones()[1:3]
        mask = polygon_mask(img.shape, [[60, 40], [240, 40], [240, 200], [60, 200]])
        levels = B.strength_map(img.shape, bones, mask, drawn=0.5, erased=0.9)
        on_bone = np.round(bones[0].points.mean(axis=0)).astype(int)
        self.assertAlmostEqual(float(levels[on_bone[1], on_bone[0]]), 0.5, places=2)
        self.assertGreater(float(levels[50, 70]), 0.85, "an erased corner gets the high level")
        self.assertEqual(float(levels[315, 5]), 0.0)


class FanTest(unittest.TestCase):
    def test_five_bones_thumb_side(self):
        left = fan([[150, 300], [150, 50]], "hand", "left")
        right = fan([[150, 300], [150, 50]], "hand", "right")
        self.assertEqual(len(left), 5)
        self.assertLess(left[0].points[-1][0], 150)
        self.assertGreater(right[0].points[-1][0], 150)
        self.assertEqual(len(fan([[150, 300], [150, 50]], "foot")), 5)


class SplitTest(unittest.TestCase):
    def test_crease_darkens_and_notch_opens(self):
        img = scene()
        fat = B.draft(img, [B.Bone([[150, 200], [150, 80]], 44, 0.9)])
        crease = SP.Crease([[150, 195], [150, 90]], 22)
        out = SP.split(fat, [crease], depth=0.6)
        self.assertLess(SP.tone(out, [crease]), SP.tone(fat, [crease]) - 30)
        # Just inside the old round tip, the notch shows the sky.
        self.assertLess(np.abs(out[66, 150].astype(int) - SKY).max(), 40)
        self.assertGreater(np.abs(fat[66, 150].astype(int) - SKY).max(), 40)


class DonorTest(unittest.TestCase):
    def test_transform_carries_line_onto_line(self):
        m = D.transform([[0, 0], [10, 0]], [[5, 5], [5, 25]])
        np.testing.assert_allclose(m @ [0, 0, 1], [5, 5], atol=1e-9)
        np.testing.assert_allclose(m @ [10, 0, 1], [5, 25], atol=1e-9)
        mirrored = D.transform([[0, 0], [10, 0]], [[5, 5], [5, 25]], mirror=True)
        np.testing.assert_allclose(mirrored @ [10, 0, 1], [5, 25], atol=1e-9)
        # A point beside the line lands on the other side of the target line.
        self.assertLess((m @ [0, 1, 1])[0], 5)
        self.assertGreater((mirrored @ [0, 1, 1])[0], 5)

    def test_place_copies_the_fragment(self):
        img = np.zeros((200, 200, 3), np.uint8)
        img[:] = SKY
        cv2.rectangle(img, (20, 20), (40, 80), (200, 40, 40), -1)
        src = np.zeros((200, 200), bool)
        src[15:86, 15:46] = True
        out, alpha = D.place(img, src, [[30, 80], [30, 20]], [[150, 180], [150, 120]], match=0.0)
        self.assertLess(np.abs(out[150, 150].astype(int) - (200, 40, 40)).max(), 10)
        self.assertGreater(float(alpha[150, 150]), 0.95)


class VariantsTest(unittest.TestCase):
    def test_counts_fingers(self):
        img = scene()
        bones = hand_bones()
        out = B.draft(img, bones, outline=1.5)
        area = V.area_for(img.shape, bones)
        width = float(np.median([b.width for b in bones]))
        anchors = [b.points[0] for b in bones]
        found, _ = V.tips(out, area, SKIN, width, anchors=anchors)
        self.assertEqual(len(found), 5)
        fewer = B.draft(img, bones[:4], outline=1.5)
        found, _ = V.tips(fewer, area, SKIN, width, anchors=anchors)
        self.assertEqual(len(found), 4)

    def test_rank_puts_right_count_first(self):
        img = scene()
        bones = hand_bones()
        area = V.area_for(img.shape, bones)
        width = float(np.median([b.width for b in bones]))
        results = [B.draft(img, bones[:3], outline=1.5), B.draft(img, bones, outline=1.5)]
        order = V.rank(results, area, SKIN, width, expected=5, anchors=[b.points[0] for b in bones])
        self.assertEqual(order[0][0], 1)


class PassesTest(unittest.TestCase):
    def test_plan_splits_erased_from_drawn(self):
        levels = np.zeros((100, 100), np.float32)
        levels[10:40, 10:40] = 0.9
        levels[50:90, 50:90] = 0.5
        erased = np.zeros((100, 100), bool)
        erased[10:40, 10:40] = True
        self.assertEqual([p.role for p in P.plan(levels)], ["subject"], "no erased mask, no background pass")
        plan = P.plan(levels, erased)
        self.assertEqual([p.role for p in plan], ["background", "subject"])
        self.assertAlmostEqual(plan[0].strength, 0.9, places=5)
        self.assertAlmostEqual(plan[1].strength, 0.5, places=5)
        self.assertIn("fingers", P.negative_for(plan[0], "lowres"))
        self.assertEqual(P.negative_for(plan[1], "lowres"), "lowres")

    def test_single_level_is_one_pass(self):
        levels = np.zeros((100, 100), np.float32)
        levels[20:80, 20:80] = 0.45
        self.assertEqual([p.role for p in P.plan(levels)], ["subject"])

    def test_paste_changes_only_the_area(self):
        img = np.random.RandomState(1).randint(0, 255, (300, 400, 3)).astype(np.uint8)
        area = np.zeros((300, 400), bool)
        area[100:150, 200:260] = True
        piece, mask, box = P.crop(img, area, side=256)
        self.assertEqual(piece.shape, (256, 256, 3))
        out = P.paste(img, np.zeros_like(piece), area, box)
        self.assertTrue((out[area] < 5).all())
        # The box of a square given in three numbers still works.
        self.assertTrue((P.paste(img, np.zeros_like(piece), area, box[:3]) == out).all())
        far = np.ones((300, 400), bool)
        far[60:190, 160:300] = False
        self.assertTrue((out[far] == img[far]).all())


    def test_an_area_longer_than_a_square_is_shown_whole(self):
        img = np.zeros((900, 300, 3), np.uint8)
        area = np.zeros((900, 300), bool)
        area[20:880, 100:200] = True
        piece, mask, (x0, y0, width, height) = P.crop(img, area, side=512)
        self.assertEqual((y0, height), (0, 900))
        self.assertEqual(piece.shape[:2], mask.shape)
        self.assertEqual(max(piece.shape), 512)


class JobTest(unittest.TestCase):
    def job(self):
        bones = hand_bones()
        return {
            "mask": [{"points": [[150, 75], [150, 130]], "width": 100}],  # over the fingers, not the palm
            "bones": [{"points": b.points.tolist(), "width": b.width} for b in bones],
            "look": {"outline": 1.5},
        }

    def test_paint_mask_erase_stroke_takes_away(self):
        m = J.paint_mask((100, 100), [{"points": [[10, 50], [90, 50]], "width": 20},
                                      {"points": [[50, 30], [50, 70]], "width": 10, "erase": True}])
        self.assertTrue(m[50, 20])
        self.assertFalse(m[50, 50])

    def test_build_bones_with_mask(self):
        img = scene()
        built = J.build(img, self.job())
        self.assertEqual(built.draft.shape, img.shape)
        roles = [p.role for p in built.plan()]
        self.assertEqual(roles, ["whole"])
        self.assertEqual(built.counting(img)["expected"], 5)

    def test_the_palm_under_new_fingers_is_not_erased(self):
        # The whole hand is painted over and only fingers are drawn: the palm became the background.
        img = scene()
        given = dict(self.job(), mask=[{"points": [[150, 75], [150, 290]], "width": 130}])
        built = J.build(img, given)
        self.assertFalse(built.erased[270, 150], "behind the bases of the fingers is the hand")
        self.assertTrue((built.draft[270, 150] == SKIN).all())
        self.assertAlmostEqual(float(built.levels[270, 150]), J.LEVELS["behind"], places=2)
        self.assertTrue(built.erased[60:140, 90:210].any(), "the old fingers still make room")

    def test_a_limb_has_no_palm(self):
        limb = B.Bone([[150, 280], [150, 180], [220, 120]], 30, preset="limb")
        self.assertFalse(B.palm_area((320, 300), [limb]).any())
        self.assertTrue(B.palm_area((320, 300), [B.Bone([[150, 200], [150, 100]], 20)])[230, 150])

    def test_build_erase_only(self):
        img = scene()
        built = J.build(img, {"mask": [{"points": [[150, 250]], "width": 40}]})
        self.assertEqual([p.role for p in built.plan()], ["background"])
        self.assertIsNone(built.counting(img))

    def passes_of(self, given):
        """What reaches the model for a job: (role, prompt, negative, strength) of each pass."""
        img = scene()
        built = J.build(img, web.clean_job(given))
        seen = []

        def inpaint(image, area, prompt, negative, strength, seed):
            seen.append((prompt, negative, round(strength, 2)))
            return image

        J.run(img, built, inpaint, count=1, seed=1, prompt="hand, five fingers", background="wall", negative="lowres")
        return built, [(one.role,) + got for one, got in zip(built.plan(), seen)]

    def test_a_painted_hand_is_mended_with_the_users_words(self):
        # It went to the model as an empty wall with "hand, fingers" forbidden, on a filled patch.
        painted = {"paint": "mend", "mask": [{"points": [[150, 75], [150, 200]], "width": 120}]}
        built, seen = self.passes_of(painted)
        self.assertEqual(seen, [("mend", "hand, five fingers", "lowres", 0.75)])
        self.assertTrue((built.draft == scene()).all(), "the pass starts from what is there")
        self.assertFalse(built.erased.any())

    def test_erasing_is_a_choice_of_its_own(self):
        stroke = [{"points": [[150, 250]], "width": 40}]
        for given in ({"paint": "erase", "mask": stroke}, {"mask": stroke}):  # the second: a job of 0.2.0
            _, seen = self.passes_of(given)
            self.assertEqual([one[:2] for one in seen], [("background", "wall")])
            self.assertIn("fingers", seen[0][2])

    def test_a_figure_and_what_is_behind_it_are_painted_together(self):
        # In two passes the room around a drawn hand came out as a blot or a thing of its own shape.
        built, seen = self.passes_of(dict(self.job(), paint="mend"))
        self.assertEqual(seen, [("whole", "hand, five fingers, wall", "lowres", 0.6)])
        self.assertTrue(built.erased.any(), "the old fingers are painted over first")
        self.assertTrue(built.plan()[0].area[built.erased].all())
        self.assertGreater(int(built.plan()[0].area.sum()), int(built.erased.sum()), "and the new ones are in it")
        no_paint = dict((k, v) for k, v in self.job().items() if k != "mask")
        _, seen = self.passes_of(no_paint)
        self.assertEqual([(one[0], one[1], one[3]) for one in seen], [("subject", "hand, five fingers", 0.5)])

    def test_an_eye_beside_a_figure_keeps_its_own_strength(self):
        eye = {"inner": [120, 200], "outer": [180, 200], "iris": [150, 200], "radius": 10}
        built, seen = self.passes_of(dict(self.job(), eyes=[eye], levels={"eye": 0.3}))
        self.assertEqual([one[0] for one in seen], ["whole", "subject"])
        self.assertFalse(built.plan()[0].area[200, 150])
        self.assertTrue(built.plan()[1].area[200, 150])

    def test_around_a_copy_the_paint_still_makes_room(self):
        copy = {"source": [[100, 100], [130, 100], [130, 130]], "from": [[100, 100], [130, 130]],
                "to": [[200, 200], [230, 230]]}
        _, seen = self.passes_of({"paint": "mend", "donors": [copy],
                                  "mask": [{"points": [[150, 280]], "width": 30}]})
        self.assertEqual([one[0] for one in seen], ["background", "subject"])

    def test_around_an_eye_or_a_crease_the_paint_is_mended_and_the_drawing_kept(self):
        eye = {"inner": [120, 200], "outer": [180, 200], "iris": [150, 200], "radius": 10}
        built, seen = self.passes_of({"paint": "mend", "eyes": [eye],
                                      "mask": [{"points": [[150, 200]], "width": 130}]})
        self.assertEqual([(one[0], one[1]) for one in seen],
                         [("mend", "hand, five fingers"), ("subject", "hand, five fingers")])
        self.assertLess(seen[1][3], 0.6, "the drawn eye keeps its own strength")
        crease = {"points": [[150, 180], [150, 220]], "width": 20}
        _, seen = self.passes_of({"paint": "mend", "creases": [crease],
                                  "mask": [{"points": [[150, 200]], "width": 130}]})
        self.assertEqual([one[0] for one in seen], ["mend", "subject"])

    def test_the_strength_of_mending_is_the_users(self):
        given = {"paint": "mend", "mask": [{"points": [[150, 100]], "width": 60}], "levels": {"mended": 0.6}}
        self.assertEqual(self.passes_of(given)[1][0][3], 0.6)

    def test_build_nothing(self):
        built = J.build(scene(), {})
        self.assertEqual(built.plan(), [])

    def test_run_ranks_by_tips(self):
        img = scene()
        built = J.build(img, self.job())
        calls = []

        def inpaint(image, area, prompt, negative, strength, seed):
            calls.append((prompt, negative, round(strength, 2), seed))
            if seed == 7:  # this seed loses a finger
                return B.draft(img, hand_bones()[:4], outline=1.5)
            return image

        variants = J.run(img, built, inpaint, count=2, seed=7, prompt="hand", background="sky", negative="bad")
        self.assertEqual([v.seed for v in variants], [8, 7])
        self.assertEqual(variants[0].tips, 5)
        self.assertEqual(calls[0][:2], ("hand, sky", "bad"))


class HostFillTest(unittest.TestCase):
    """A host with a model for removing things fills what is erased with it, in the run alone."""

    def test_only_the_hole_is_taken_from_it(self):
        from anatomy_fix import erase as E
        rgb = np.full((80, 80, 3), 100, np.uint8)
        rgb[:, :30] = (220, 180, 160)  # the skin beside the hole
        hole = np.zeros((80, 80), bool)
        hole[30:50, 30:50] = True
        seen = []

        def way(image, hidden):
            seen.append(hidden.copy())
            return np.full_like(image, 7)

        with E.filling(way):
            out = E.erase(rgb, hole, 10, avoid=(220, 180, 160))
        self.assertTrue((out[hole] == 7).all())
        self.assertTrue((out[~hole] == rgb[~hole]).all(), "nothing beside the hole changes")
        self.assertTrue(seen[0][40, 28], "the skin beside it is not carried on")
        self.assertFalse(seen[0][40, 55])
        self.assertTrue((E.erase(rgb, hole)[hole] != 7).any(), "over with the run")

    def test_a_run_fills_with_it(self):
        import time
        from PIL import Image
        from anatomy_fix import web

        got = []

        class Host(web.Host):
            def can_inpaint(self):
                return True

            def filler(self):
                return lambda image, hidden: np.full_like(image, 7)

            def inpaint(self, image, area, prompt, negative, strength, seed, model, guide=None):
                got.append(image.copy())
                return image

        session = web.new_session(Image.new("RGB", (96, 96), (90, 120, 160)))
        job = {"mask": [{"points": [[40, 40], [50, 40]], "width": 20}], "paint": "erase"}
        self.assertEqual(web.answer_run({"session": session.id, "job": job, "model": {"count": 1}}, Host())[0], 200)
        end = time.time() + 10
        while not session.run.done and time.time() < end:
            time.sleep(0.01)
        self.assertIsNone(session.run.error)
        self.assertEqual(tuple(got[0][40, 45]), (7, 7, 7))
        self.assertNotEqual(tuple(session.built.draft[40, 45]), (7, 7, 7), "the draft shown while painting stays quick")

    def test_a_host_without_one_gets_pieces_of_the_picture(self):
        # A smooth fill over leaves or bricks is a blot, and the model made a thing of that shape out of it.
        import time
        from PIL import Image
        from anatomy_fix import web

        rng = np.random.default_rng(3)
        leaves = cv2.resize(rng.integers(60, 200, (75, 75, 3), np.uint8), (300, 300), interpolation=cv2.INTER_NEAREST)
        got = []

        class Host(web.Host):
            def can_inpaint(self):
                return True

            def inpaint(self, image, area, prompt, negative, strength, seed, model, guide=None):
                got.append(image.copy())
                return image

        session = web.new_session(Image.fromarray(leaves))
        job = {"mask": [{"points": [[120, 150], [180, 150]], "width": 80}], "paint": "erase"}
        self.assertEqual(web.answer_run({"session": session.id, "job": job, "model": {"count": 1}}, Host())[0], 200)
        end = time.time() + 30
        while not session.run.done and time.time() < end:
            time.sleep(0.01)
        self.assertIsNone(session.run.error)
        inside = (slice(130, 170), slice(110, 190))
        self.assertLess(session.built.draft[inside].std(), 0.4 * leaves[inside].std(), "the quick fill is smooth")
        self.assertGreater(got[0][inside].std(), 0.7 * leaves[inside].std(), "a run fills with what the surroundings look like")
        outside = np.ones((300, 300), bool)
        outside[100:200, 70:230] = False
        self.assertTrue((got[0][outside] == leaves[outside]).all())

    def test_the_patch_fill_takes_any_hole(self):
        from anatomy_fix.patch import patch_fill
        rgb = np.random.default_rng(1).integers(0, 255, (90, 120, 3), np.uint8)
        for box in ((0, 90, 0, 120), (0, 30, 0, 40), (44, 46, 50, 52), (0, 90, 30, 60), (3, 87, 3, 117)):
            hole = np.zeros((90, 120), bool)
            hole[box[0]:box[1], box[2]:box[3]] = True
            out = patch_fill(rgb, hole)
            self.assertEqual((out.shape, out.dtype), (rgb.shape, rgb.dtype))
            self.assertTrue((out[~hole] == rgb[~hole]).all())
        self.assertTrue((patch_fill(rgb, np.zeros((90, 120), bool)) == rgb).all())
        one = patch_fill(rgb, hole)
        self.assertTrue((one == patch_fill(rgb, hole)).all(), "the same each time")


if __name__ == "__main__":
    unittest.main()
