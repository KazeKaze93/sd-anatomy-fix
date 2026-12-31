"""The editor's server side, called as the routes call it, with a host that fakes the
model pass.

    python -m unittest discover -s tests -v
"""
import io
import os
import sys
import time
import unittest

import numpy as np
from PIL import Image, PngImagePlugin

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import job as J  # noqa: E402
from anatomy_fix import web  # noqa: E402
from test_core import hand_bones, scene  # noqa: E402


class FakeHost(web.Host):
    name = "fake"

    def __init__(self):
        self.calls = []

    def can_inpaint(self):
        return True

    def samplers(self):
        return ["Euler a"]

    def inpaint(self, image, area, prompt, negative, strength, seed, model):
        self.calls.append((prompt, round(strength, 2), seed, model["steps"]))
        out = image.copy()
        out[area] = (out[area] * 0.9).astype(np.uint8)  # something changed, only in the area
        return out


def png_bytes(rgb, parameters=None):
    info = None
    if parameters:
        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", parameters)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, "PNG", pnginfo=info)
    return buffer.getvalue()


def job():
    return {
        "mask": [{"points": [[150, 75], [150, 130]], "width": 100}],
        "bones": [{"points": b.points.tolist(), "width": b.width} for b in hand_bones()],
    }


def wait(session_id, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        status, state = web.answer_run_state({"session": session_id})
        if state.get("done"):
            return state
        time.sleep(0.05)
    raise AssertionError("the run did not finish")


class WebTest(unittest.TestCase):
    def open(self):
        parameters = "a girl waving\nNegative prompt: lowres\nSteps: 20, Sampler: Euler a, Seed: 1"
        status, payload = web.answer_upload(png_bytes(scene(), parameters), "test.png")
        self.assertEqual(status, 200)
        return payload

    def test_upload_reads_prompts(self):
        payload = self.open()
        self.assertEqual((payload["prompt"], payload["negative"]), ("a girl waving", "lowres"))
        self.assertEqual((payload["width"], payload["height"]), (300, 320))

    def test_upload_rejects_junk(self):
        self.assertEqual(web.answer_upload(b"not an image", "x")[0], 400)
        self.assertEqual(web.answer_upload(b"", "x")[0], 400)

    def test_draft_and_images(self):
        payload = self.open()
        status, answer = web.answer_draft({"session": payload["session"], "job": job()})
        self.assertEqual(status, 200)
        self.assertEqual([p["role"] for p in answer["plan"]], ["background", "subject"])
        self.assertEqual(answer["expected"], 5)
        session = web.get_session(payload["session"])
        for which in ("image", "draft", "levels", "result"):
            self.assertTrue(web.session_png(session, which).startswith(b"\x89PNG"), which)
        self.assertIsNone(web.session_png(session, "variant-1"))
        self.assertIsNone(web.session_png(session, "nonsense"))

    def test_clean_job_drops_junk(self):
        cleaned = web.clean_job({"mask": [{"points": [[1, "x"]]}, {"points": [[1, 2]], "width": 1e9}],
                                 "bones": [{"points": [[0, 0]]}], "donors": [{"source": [[0, 0]]}],
                                 "look": {"outline": "nan"}, "levels": {"drawn": 5}})
        self.assertEqual(len(cleaned["mask"]), 1)
        self.assertEqual(cleaned["mask"][0]["width"], web.LIMITS["width"][1])
        self.assertEqual(cleaned["bones"], [])
        self.assertEqual(cleaned["donors"], [])
        self.assertEqual(cleaned["levels"]["drawn"], web.LIMITS["drawn"][1])

    def test_run_pick_apply_undo(self):
        host = FakeHost()
        payload = self.open()
        sid = payload["session"]
        model = {"prompt": "a girl waving", "background": "sky", "count": 3, "seed": 10, "steps": 12}
        status, state = web.answer_run({"session": sid, "job": job(), "model": model}, host)
        self.assertEqual(status, 200)
        state = wait(sid)
        self.assertIsNone(state["error"])
        self.assertEqual(state["made"], 3)
        self.assertEqual(sorted(v["seed"] for v in state["variants"]), [10, 11, 12])
        self.assertTrue(all(v["tips"] is not None for v in state["variants"]))
        # Two passes a variant: the background first, with its own prompt.
        self.assertEqual(len(host.calls), 6)
        self.assertEqual(host.calls[0][0], "sky")
        self.assertEqual(host.calls[1][0], "a girl waving")
        self.assertEqual(host.calls[0][3], 12)

        seed = state["variants"][0]["seed"]
        session = web.get_session(sid)
        self.assertTrue(web.session_png(session, "variant-%d" % seed).startswith(b"\x89PNG"))
        self.assertEqual(web.answer_pick({"session": sid, "seed": 999})[0], 400)
        self.assertEqual(web.answer_pick({"session": sid, "seed": seed})[0], 200)
        sent = web.result_image(sid)
        self.assertIn("Negative prompt", sent.info["parameters"])

        status, applied = web.answer_apply({"session": sid})
        self.assertEqual((status, applied["history"]), (200, 1))
        status, undone = web.answer_undo({"session": sid})
        self.assertEqual((status, undone["history"]), (200, 0))
        self.assertEqual(web.answer_undo({"session": sid})[0], 400)

    def test_run_needs_a_host_and_a_job(self):
        payload = self.open()
        self.assertEqual(web.answer_run({"session": payload["session"], "job": job()}, web.Host())[0], 400)
        self.assertEqual(web.answer_run({"session": payload["session"], "job": {}}, FakeHost())[0], 400)

    def test_stop_ends_the_run_early(self):
        class Slow(FakeHost):
            def inpaint(self, *args):
                time.sleep(0.2)
                return FakeHost.inpaint(self, *args)

        payload = self.open()
        sid = payload["session"]
        web.answer_run({"session": sid, "job": job(), "model": {"count": 10, "seed": 1}}, Slow())
        time.sleep(0.3)
        web.answer_run_stop({"session": sid})
        state = wait(sid)
        self.assertTrue(state["stopped"])
        self.assertLess(state["made"], 10)

    def test_fan(self):
        status, answer = web.answer_fan({"line": [[150, 300], [150, 50]], "kind": "hand", "thumb": "right"})
        self.assertEqual(status, 200)
        self.assertEqual(len(answer["bones"]), 5)
        self.assertGreater(answer["bones"][0]["points"][-1][0], 150)
        self.assertEqual(web.answer_fan({"line": [[1, 1]]})[0], 400)
        self.assertEqual(web.answer_fan({"line": [[1, 1], [1, 1]]})[0], 400)

    def test_unknown_session(self):
        self.assertEqual(web.answer_draft({"session": "nope", "job": {}})[0], 404)

    def test_ui_html_rewrites_assets(self):
        dist = os.path.join(web.BASE_DIR, "ui", "dist", "index.html")
        if not os.path.exists(dist):
            self.skipTest("the editor is not built")
        html = web.ui_html("/base")
        self.assertIn('src="/base/assets/index.js?v=', html)


class PageFilesTest(unittest.TestCase):
    def test_the_page_finds_its_files_wherever_the_extensions_lie(self):
        import tempfile
        before = os.getcwd()
        away = tempfile.mkdtemp()
        try:
            os.chdir(away)  # the host's folder; the extension lies in another, as with --data-dir
            whole = web.ui_html()
            self.assertIn("/file=%s/ui/dist/assets/index.js" % web.BASE_DIR.replace(os.sep, "/").replace(" ", "%20"), whole)
            inside = os.path.join(away, "extensions", web.EXTENSION, "ui", "dist")
            os.makedirs(inside)
            open(os.path.join(inside, "index.html"), "w").close()
            self.assertIn('"/file=extensions/%s/ui/dist/assets/index.js' % web.EXTENSION, web.ui_html())
        finally:
            os.chdir(before)


class SettingsTest(unittest.TestCase):
    def test_the_strength_of_erasing_kept_as_the_old_default_gives_way(self):
        import json
        import tempfile
        before = web.SETTINGS_FILE
        web.SETTINGS_FILE = os.path.join(tempfile.mkdtemp(), "settings.json")
        try:
            for levels, kept in (({"erased": 0.9, "drawn": 0.4}, {"drawn": 0.4}), ({"erased": 0.8}, {"erased": 0.8}),
                                 ({"erased": 0.9, "mended": 0.75}, {"erased": 0.9, "mended": 0.75})):
                with open(web.SETTINGS_FILE, "w") as handle:
                    json.dump({"levels": levels}, handle)
                self.assertEqual(web.load_settings()["levels"], dict(J.LEVELS, **kept))

            class Filled(web.Host):
                def filler(self):
                    return lambda image, hidden: image

            for host, levels, behind in ((web.Host(), {"drawn": 0.4}, 0.6), (Filled(), {"drawn": 0.4}, 0.45),
                                         (Filled(), {"behind": 0.7}, 0.7)):
                with open(web.SETTINGS_FILE, "w") as handle:
                    json.dump({"levels": levels}, handle)
                self.assertEqual(web.load_settings(web.levels_for(host))["levels"]["behind"], behind)
        finally:
            web.SETTINGS_FILE = before


if __name__ == "__main__":
    unittest.main()
