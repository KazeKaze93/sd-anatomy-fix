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
        optional = list(nodes.AnatomyFix.INPUT_TYPES()["optional"])
        self.assertEqual(optional[-1], "layout", "saved workflows keep widget values by position")


if __name__ == "__main__":
    unittest.main()
