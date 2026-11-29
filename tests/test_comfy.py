"""The ComfyUI side without ComfyUI: the node reads the job the editor wrote, and the node's
image is opened by the editor's route.

    python -m unittest discover -s tests -v
"""
import json
import os
import sys
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from anatomy_fix import web  # noqa: E402


def load_nodes():
    """comfy_nodes.py as the package ComfyUI imports it, with torch when it is there."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sd_anatomy_fix_test.comfy_nodes", os.path.join(HERE, "comfy_nodes.py"),
        submodule_search_locations=None)
    package = type(sys)("sd_anatomy_fix_test")
    package.__path__ = [HERE]
    sys.modules["sd_anatomy_fix_test"] = package
    sys.modules["sd_anatomy_fix_test.anatomy_fix"] = sys.modules["anatomy_fix"]
    for name in list(sys.modules):
        if name.startswith("anatomy_fix."):
            sys.modules["sd_anatomy_fix_test." + name] = sys.modules[name]
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NodeRouteTest(unittest.TestCase):
    def test_editor_opens_the_nodes_image(self):
        self.assertEqual(web.answer_node({"node": "missing"})[0], 404)
        web.remember_node_image("7", Image.fromarray(np.zeros((40, 50, 3), np.uint8)))
        status, payload = web.answer_node({"node": "7"})
        self.assertEqual(status, 200)
        self.assertEqual((payload["width"], payload["height"]), (50, 40))

    def test_only_the_last_images_are_kept(self):
        for n in range(40):
            web.remember_node_image("n%d" % n, Image.fromarray(np.zeros((4, 4, 3), np.uint8)))
        self.assertNotIn("n0", web.NODE_IMAGES)
        self.assertIn("n39", web.NODE_IMAGES)


class NodeJobTest(unittest.TestCase):
    def test_read_job(self):
        nodes = load_nodes()
        if nodes is None:
            self.skipTest("torch is not installed")
        layout = json.dumps({"job": {"bones": [{"points": [[1, 2], [3, 40]], "width": 5}], "levels": {"drawn": 5}}})
        job = nodes.read_job(layout)
        self.assertEqual(len(job["bones"]), 1)
        self.assertEqual(job["levels"]["drawn"], web.LIMITS["drawn"][1])
        self.assertEqual(nodes.read_job("not json")["bones"], [])
        self.assertEqual(nodes.read_job("")["bones"], [])

    def test_inputs_keep_layout_last(self):
        nodes = load_nodes()
        if nodes is None:
            self.skipTest("torch is not installed")
        for node in (nodes.AnatomyFix, nodes.AnatomyFixDraft):
            optional = list(node.INPUT_TYPES()["optional"])
            self.assertEqual(optional[-1], "layout", "saved workflows keep widget values by position")
        # Inputs added after the first release come after the ones it had.
        optional = list(nodes.AnatomyFix.INPUT_TYPES()["optional"])
        self.assertEqual(optional[:2], ["control_net", "union_controlnet"])

    def test_draft_node(self):
        nodes = load_nodes()
        if nodes is None:
            self.skipTest("torch is not installed")
        import torch
        image = torch.full((1, 120, 160, 3), 0.8)
        layout = json.dumps({"job": {"mask": [{"points": [[60, 60], [90, 60]], "width": 20}],
                                     "bones": [{"points": [[70, 40], [72, 90]], "width": 8}]}})
        draft, mask, strength = nodes.AnatomyFixDraft().run(image, layout, unique_id="d1")
        self.assertEqual(tuple(draft.shape), (1, 120, 160, 3))
        self.assertEqual(tuple(mask.shape), (1, 120, 160))
        self.assertEqual(tuple(strength.shape), (1, 120, 160))
        self.assertGreater(float(mask.sum()), 0)
        self.assertLessEqual(float(strength.max()), 1.0)
        self.assertTrue(bool(((strength > 0.02) == (mask > 0.5)).all()), "the mask is where the strength is")
        self.assertIn("d1", web.NODE_IMAGES, "the editor opens on the node's image")
        # Nothing marked: the picture comes back as it was, with an empty mask.
        draft, mask, strength = nodes.AnatomyFixDraft().run(image, "", unique_id=None)
        self.assertTrue(torch.allclose(draft, image, atol=1 / 255.0))
        self.assertEqual(float(mask.sum()), 0.0)


class SoftMaskTest(unittest.TestCase):
    def test_soft_mask(self):
        from anatomy_fix import passes
        levels = np.zeros((60, 60), np.float32)
        levels[20:40, 20:40] = 0.5
        levels[25:35, 25:35] = 0.8
        area = levels > 0.02
        mask = passes.soft_mask(area, levels, 0.5)
        self.assertAlmostEqual(float(mask[30, 30]), 1.0, places=5)  # above the pass's level: full
        self.assertAlmostEqual(float(mask[22, 22]), 1.0, places=5)  # at it: full
        self.assertEqual(float(mask[5, 5]), 0.0)                    # outside: untouched
        low = passes.soft_mask(area, levels, 1.0)
        self.assertAlmostEqual(float(low[22, 22]), 0.5, places=5)   # half the level: half as much

    def test_model_setting(self):
        self.assertIs(web.clean_model({})["soft"], False)
        self.assertIs(web.clean_model({"soft": True})["soft"], True)
        self.assertIs(web.clean_model({"soft": "yes"})["soft"], False)


if __name__ == "__main__":
    unittest.main()
