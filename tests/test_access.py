"""Who the editor's addresses answer: the host's login, and what only the page on this computer may ask."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import web  # noqa: E402

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
except (ImportError, RuntimeError):  # RuntimeError: no httpx
    FastAPI = None

HOME = {"host": "127.0.0.1:7860", "sec-fetch-site": "same-origin"}
ELSEWHERE = [("192.168.1.20", {"host": "192.168.1.5:7860"}), ("127.0.0.1", {"host": "abc.gradio.live"}),
             ("127.0.0.1", {"host": "evil.example:7860"}), ("127.0.0.1", {"host": "127.0.0.1:7860", "x-forwarded-for": "9.9.9.9"}),
             ("127.0.0.1", {"host": "127.0.0.1:7860", "origin": "http://evil.example"}),
             ("127.0.0.1", {"host": "127.0.0.1:7860", "sec-fetch-site": "cross-site"})]


def picture(path):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (64, 64), (200, 200, 200)).save(path)


@unittest.skipIf(FastAPI is None, "no FastAPI here")
class AccessTest(unittest.TestCase):
    def setUp(self):
        self.box = tempfile.TemporaryDirectory()
        self.addCleanup(self.box.cleanup)
        self.root = os.path.realpath(self.box.name)
        self.app = FastAPI()
        outer = self

        class Host(web.Host):
            def save(self, image, parameters, tab):
                if tab == "img2img":
                    raise OSError(28, "No space left on device", os.path.join(outer.root, "saved.png"))
                return os.path.join(outer.root, "saved.png")

        web.register(self.app, Host())

    def ask(self, method, address, headers, client="127.0.0.1", **given):
        async def app(scope, receive, send):
            await self.app(dict(scope, client=(client, 5000)), receive, send)
        return TestClient(app, base_url="http://127.0.0.1:7860").request(method, address, headers=headers, **given)

    def test_the_host_login_is_asked_for(self):
        self.assertEqual(self.ask("GET", "/anatomy_fix/options", HOME).status_code, 200)
        self.app.auth, self.app.tokens = {"me": "x"}, {"good": "me"}
        self.assertEqual(self.ask("GET", "/anatomy_fix/options", HOME).status_code, 401)
        self.assertEqual(self.ask("GET", "/anatomy_fix/options", dict(HOME, cookie="access-token-unsecure=bad")).status_code, 401)
        self.assertEqual(self.ask("GET", "/anatomy_fix/options", dict(HOME, cookie="access-token-unsecure=good")).status_code, 200)

    def test_only_the_page_here_is_told_the_folder_of_a_saved_picture(self):
        picture(os.path.join(self.root, "a.png"))
        with open(os.path.join(self.root, "a.png"), "rb") as handle:
            session = self.ask("POST", "/anatomy_fix/session", HOME, content=handle.read()).json()["session"]
        saved = self.ask("POST", "/anatomy_fix/save", HOME, json={"session": session}).json()["path"]
        self.assertTrue(os.path.isabs(saved))
        for client, headers in ELSEWHERE:
            told = self.ask("POST", "/anatomy_fix/save", headers, client, json={"session": session}).json()["path"]
            self.assertEqual(told, os.path.basename(told), headers)
            failed = self.ask("POST", "/anatomy_fix/save", headers, client, json={"session": session, "tab": "img2img"}).json()
            self.assertIn("No space left", failed["error"])
            self.assertIn("saved.png", failed["error"])
            self.assertNotIn(os.path.basename(self.root), failed["error"])


if __name__ == "__main__":
    unittest.main()
