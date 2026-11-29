"""The editor outside the host: a small FastAPI server with the same routes.

    python dev/serve.py [--port 7871] [--comfy http://127.0.0.1:8198] [--checkpoint NAME] [--image PATH]

Open http://127.0.0.1:7871/anatomy_fix/ui and drop an image on the page. Without --comfy
the model pass is faked (the area is darkened a little), which is enough to try the
editor; with --comfy it runs on a ComfyUI instance through dev/comfy.py. --image serves a
picture at /dev/image, for scripted checks that cannot drop a file.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "dev"))

from anatomy_fix import web  # noqa: E402


class FakeHost(web.Host):
    name = "dev"

    def can_inpaint(self):
        return True

    def samplers(self):
        return ["Euler a", "DPM++ 2M"]

    def controlnets(self):
        return ["diffusion_pytorch_model_promax.safetensors", "OpenPoseXL2.safetensors"]

    def inpaint(self, image, area, prompt, negative, strength, seed, model, guide=None):
        import time
        time.sleep(0.4)
        out = image.copy()
        out[area] = (out[area].astype(np.float32) * (1.0 - 0.15 * strength)).astype(np.uint8)
        return out


class ComfyHost(FakeHost):
    """The masked pass on a ComfyUI instance, cropped and pasted back as "only masked"."""

    def __init__(self, url, checkpoint):
        import comfy
        comfy.URL = url.rstrip("/")
        if checkpoint:
            comfy.CKPT = checkpoint
        self.comfy = comfy

    def samplers(self):
        return ["euler_ancestral"]

    def inpaint(self, image, area, prompt, negative, strength, seed, model, guide=None):
        return self.comfy.inpaint(image, area, prompt, negative, strength, seed, side=int(model["resolution"]),
                                  pad=int(model["padding"]), blur=float(model["blur"]), steps=int(model["steps"]),
                                  cfg=float(model["cfg"]), guide=guide)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7871)
    parser.add_argument("--comfy", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--image", default=None)
    args = parser.parse_args()

    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse

    app = FastAPI()
    host = ComfyHost(args.comfy, args.checkpoint) if args.comfy else FakeHost()
    web.register(app, host)
    root = os.path.realpath(HERE)

    # The host's own file route, which the page's assets are served from.
    @app.get("/file={path:path}")
    def files(path: str):
        if path.startswith("extensions/%s/" % web.EXTENSION):
            path = path[len("extensions/%s/" % web.EXTENSION):]
        full = os.path.realpath(os.path.join(root, path))
        if not full.startswith(root + os.sep) or not os.path.isfile(full):
            return JSONResponse({"error": "no such file"}, status_code=404)
        kind = "text/javascript" if full.endswith(".js") else None
        return FileResponse(full, media_type=kind, headers={"Cache-Control": "no-cache"})

    if args.image:
        # Also as the image of a ComfyUI node "1", for trying the editor's node mode.
        from PIL import Image
        web.remember_node_image("1", Image.open(args.image))

        @app.get("/dev/image")
        def sample():
            return FileResponse(args.image, headers={"Cache-Control": "no-cache"})

    print("Anatomy Fix editor: http://127.0.0.1:%d%s/ui (%s)" % (args.port, web.PREFIX, host.name))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
