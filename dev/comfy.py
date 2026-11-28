"""A small ComfyUI client for prototype checks: txt2img for test pictures, and the masked
inpaint pass over a draft, done the way WebUI's "only masked" does it (crop around the
mask, work at full size, paste back with a soft edge).

    python dev/comfy.py txt2img OUT_DIR --prompt "..." [--seeds 1 2 3] [--size 832 1216]
    python dev/comfy.py inpaint DRAFT_DIR --prompt "..." [--strength 0.4 0.5] [--count 4] [--diff]

--diff takes the denoise per pixel from strength.png (Differential Diffusion) instead of
one --strength for the whole mask; results are diff_<n>.png and diffs.png.

DRAFT_DIR holds draft.png and mask.png from dev/bones_demo.py. Results go next to them as
pass_<strength>_<n>.png and passes.png.
"""
import argparse
import io
import json
import os
import time
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np
from PIL import Image

URL = "http://127.0.0.1:8198"
CKPT = "nyx_v2.fp16.safetensors"
NEGATIVE = "worst quality, low quality, bad anatomy, bad hands, extra fingers, missing fingers, fused fingers"


def _post(path, data, content_type="application/json"):
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": content_type})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _get(path):
    with urllib.request.urlopen(URL + path, timeout=60) as r:
        return r.read()


def upload(array, name):
    """Put an RGB or gray array into ComfyUI's input folder; returns the stored name."""
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, "PNG")
    boundary = uuid.uuid4().hex
    body = (("--%s\r\nContent-Disposition: form-data; name=\"image\"; filename=\"%s\"\r\n"
             "Content-Type: image/png\r\n\r\n" % (boundary, name)).encode("utf-8") + buf.getvalue()
            + ("\r\n--%s\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--%s--\r\n"
               % (boundary, boundary)).encode("utf-8"))
    return _post("/upload/image", body, "multipart/form-data; boundary=" + boundary)["name"]


def run(graph):
    """Queue a graph, wait for it, return the images it saved as RGB arrays."""
    prompt_id = _post("/prompt", json.dumps({"prompt": graph, "client_id": "anatomy-fix-dev"}).encode("utf-8"))["prompt_id"]
    while True:
        history = json.loads(_get("/history/" + prompt_id).decode("utf-8"))
        if prompt_id in history:
            entry = history[prompt_id]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(json.dumps(entry["status"])[:2000])
            break
        time.sleep(0.5)
    out = []
    for node in entry["outputs"].values():
        for img in node.get("images", []):
            query = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
            out.append(np.asarray(Image.open(io.BytesIO(_get("/view?" + query))).convert("RGB")))
    return out


def _base(prompt, negative, seed, steps, cfg, denoise, latent):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["1", 1]}},
        "9": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
                                                   "latent_image": latent, "seed": seed, "steps": steps, "cfg": cfg,
                                                   "sampler_name": "euler_ancestral", "scheduler": "normal",
                                                   "denoise": denoise}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "anatomyfix"}},
    }


def txt2img(prompt, negative, seed, width, height, steps=28, cfg=5.0):
    graph = _base(prompt, negative, seed, steps, cfg, 1.0, ["4", 0])
    graph["4"] = {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
    return run(graph)[0]


def crop_box(mask, pad, side):
    """The square around the mask with `pad` pixels to spare, as WebUI's only-masked takes it."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    size = max(x1 - x0, y1 - y0, 64)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    size = min(size, min(h, w))
    x0 = int(round(min(max(cx - size / 2.0, 0), w - size)))
    y0 = int(round(min(max(cy - size / 2.0, 0), h - size)))
    return x0, y0, int(size)


def inpaint(draft, mask, prompt, negative, strength, seed, side=1024, pad=48, blur=6, steps=28, cfg=5.0,
            levels=None):
    """levels: a float map of the denoise each pixel may take (strength.png). With it the
    pass runs through Differential Diffusion at the map's highest value, and `strength`
    is ignored."""
    x0, y0, size = crop_box(mask, pad, side)
    crop = cv2.resize(draft[y0:y0 + size, x0:x0 + size], (side, side), interpolation=cv2.INTER_LANCZOS4)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), blur)
    soft = np.maximum(soft, mask.astype(np.float32))
    given = soft
    if levels is not None:
        strength = float(levels.max())
        given = levels / max(strength, 1e-6)
    crop_mask = cv2.resize(given[y0:y0 + size, x0:x0 + size], (side, side), interpolation=cv2.INTER_LINEAR)
    name_img = upload(crop, "af_crop.png")
    name_mask = upload((np.clip(crop_mask, 0, 1) * 255).astype(np.uint8), "af_mask.png")
    graph = _base(prompt, negative, seed, steps, cfg, strength, ["7", 0])
    if levels is not None:
        graph["8"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["1", 0]}}
        graph["9"]["inputs"]["model"] = ["8", 0]
    graph["4"] = {"class_type": "LoadImage", "inputs": {"image": name_img}}
    graph["5"] = {"class_type": "LoadImageMask", "inputs": {"image": name_mask, "channel": "red"}}
    graph["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}}
    graph["7"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["6", 0], "mask": ["5", 0]}}
    result = run(graph)[0]
    back = cv2.resize(result, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = draft.astype(np.float32).copy()
    a = soft[y0:y0 + size, x0:x0 + size, None]
    out[y0:y0 + size, x0:x0 + size] = out[y0:y0 + size, x0:x0 + size] * (1 - a) + back * a
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["txt2img", "inpaint"])
    parser.add_argument("folder")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative", default=NEGATIVE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--size", type=int, nargs=2, default=[832, 1216])
    parser.add_argument("--strength", type=float, nargs="+", default=[0.4, 0.5])
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--diff", action="store_true", help="per-pixel denoise from strength.png")
    parser.add_argument("--erase-prompt", default=None,
                        help="two passes: the erased area first, with this prompt (the background, no hands), "
                             "at its strength from strength.png; then the drawn fingers with --prompt")
    args = parser.parse_args()
    if not os.path.isdir(args.folder):
        os.makedirs(args.folder)
    if args.mode == "txt2img":
        for seed in args.seeds:
            image = txt2img(args.prompt, args.negative, seed, args.size[0], args.size[1])
            Image.fromarray(image).save(os.path.join(args.folder, "gen_%d.png" % seed))
            print("gen_%d.png" % seed)
        return
    draft = np.asarray(Image.open(os.path.join(args.folder, "draft.png")).convert("RGB"))
    mask = np.asarray(Image.open(os.path.join(args.folder, "mask.png")).convert("L")) > 127
    if args.erase_prompt is not None:
        levels = np.asarray(Image.open(os.path.join(args.folder, "strength.png")).convert("L")).astype(np.float32) / 255.0
        top = float(levels.max())
        drawn = float(np.median(levels[levels > 0.02]))
        erased_area = levels > (top + drawn) / 2.0 if top > drawn + 0.1 else np.zeros_like(mask)
        drawn_area = (levels > 0.02) & ~erased_area
        row = []
        for n in range(args.count):
            image = draft
            if erased_area.any():
                image = inpaint(image, erased_area, args.erase_prompt, args.negative + ", hand, fingers, arm",
                                top, args.seeds[0] + n)
            image = inpaint(image, drawn_area, args.prompt, args.negative, drawn, args.seeds[0] + n)
            Image.fromarray(image).save(os.path.join(args.folder, "two_%d.png" % n))
            row.append(image)
            print("two_%d.png" % n)
        Image.fromarray(np.concatenate(row, axis=1)).save(os.path.join(args.folder, "twos.png"))
        return
    levels = None
    if args.diff:
        levels = np.asarray(Image.open(os.path.join(args.folder, "strength.png")).convert("L")).astype(np.float32) / 255.0
        mask = mask | (levels > 0.02)
    rows = []
    for strength in ([0.0] if args.diff else args.strength):
        row = []
        for n in range(args.count):
            image = inpaint(draft, mask, args.prompt, args.negative, strength, args.seeds[0] + n, levels=levels)
            name = ("diff_%d.png" % n) if args.diff else ("pass_%.2f_%d.png" % (strength, n))
            Image.fromarray(image).save(os.path.join(args.folder, name))
            row.append(image)
            print(name)
        rows.append(np.concatenate(row, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(os.path.join(args.folder, "diffs.png" if args.diff else "passes.png"))


if __name__ == "__main__":
    main()
