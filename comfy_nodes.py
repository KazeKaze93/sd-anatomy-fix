"""ComfyUI node: place it after VAE Decode.

What to fix is set in the editor (the "Open editor" button on the node), which keeps the
whole job in the node's hidden `layout` widget. The node builds the draft from it and runs
the same passes the A1111 family runs: a background pass over what was erased, then the pass
over the drawn parts, with a ControlNet when a guide is set and a ControlNet is connected.
It returns the variants best first, the draft, and the mask of the worked area.

Anatomy Fix Draft opens the same editor and returns only the draft, the mask and the strength
map, for a pass of the user's own (an inpaint model, a detailer, Differential Diffusion).
"""
import json

import cv2
import numpy as np
import torch
from PIL import Image

from .anatomy_fix import job as J
from .anatomy_fix import passes as P
from .anatomy_fix import web
from .anatomy_fix.erase import filling
from .anatomy_fix.patch import patch_fill

# What the guide kinds are to a union ControlNet (comfy/cldm/control_types.py).
UNION_TYPES = {"depth": "depth", "skeleton": "openpose", "outline": "canny/lineart/anime_lineart/mlsd"}


def read_job(layout):
    """The job the editor wrote into the layout widget, cleaned as the routes clean it."""
    try:
        data = json.loads(layout) if layout else {}
    except (TypeError, ValueError):
        data = {}
    data = data if isinstance(data, dict) else {}
    return web.clean_job(data.get("job"))


def _sampler_choices():
    try:
        import comfy.samplers
        return comfy.samplers.KSampler.SAMPLERS, comfy.samplers.KSampler.SCHEDULERS
    except ImportError:  # outside ComfyUI
        return ["euler_ancestral"], ["normal"]


def _encode(clip, text):
    import nodes
    return nodes.CLIPTextEncode().encode(clip, text)[0]


def _union(control_net, kind):
    """A union ControlNet told which kind of guide it gets; others are left as they are."""
    try:
        from comfy.cldm.control_types import UNION_CONTROLNET_TYPES
    except ImportError:
        return control_net
    number = UNION_CONTROLNET_TYPES.get(UNION_TYPES.get(kind, ""), -1)
    net = control_net.copy()
    net.set_extra_arg("control_type", [number] if number >= 0 else [])
    return net


def _differential(model):
    """The model wrapped by ComfyUI's Differential Diffusion, or None where it is missing.
    Newer ComfyUI has it as a schema node (execute), older as a plain one (apply)."""
    try:
        from comfy_extras.nodes_differential_diffusion import DifferentialDiffusion
    except ImportError:
        return None
    if hasattr(DifferentialDiffusion, "execute"):
        out = DifferentialDiffusion.execute(model)
        return getattr(out, "result", out)[0]
    return DifferentialDiffusion().apply(model)[0]


def build_frames(image, layout, unique_id=None):
    """The editor's job built on each frame of the batch: (rgb, Built) pairs. The first
    frame is kept for the editor opened on this node."""
    job = read_job(layout)
    out = []
    for index, frame in enumerate(image):
        rgb = (frame[..., :3].detach().float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if index == 0 and unique_id is not None:
            web.remember_node_image(unique_id, Image.fromarray(rgb))  # what the editor opens with
        with filling(patch_fill):
            out.append((rgb, J.build(rgb, job)))
    return out


def _tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array).astype(np.float32))


class Pass(object):
    """One masked inpaint with the workflow's model, done as the A1111 family's "only
    masked" does: a square around the area, enlarged to `resolution`, pasted back through
    the area's soft edge.

    With `levels` (the strength map) and `differential`, the model runs through Differential
    Diffusion and the noise mask is the map, not the area: each pixel is repainted as
    strongly as the map says."""

    def __init__(self, model, clip, vae, sampler, scheduler, steps, cfg, resolution, padding, control_net=None,
                 union=False, levels=None, differential=False):
        self.model, self.clip, self.vae = model, clip, vae
        self.sampler, self.scheduler, self.steps, self.cfg = sampler, scheduler, steps, cfg
        self.resolution, self.padding = resolution, padding
        self.control_net, self.union = control_net, union
        self.levels = levels
        if differential and levels is not None:
            wrapped = _differential(model)
            if wrapped is None:
                print("[Anatomy Fix] Differential Diffusion is not in this ComfyUI: the pass runs without it")
            else:
                self.model = wrapped
        self.differential = self.model is not model
        self._texts = {}

    def conditioning(self, text):
        if text not in self._texts:
            self._texts[text] = _encode(self.clip, text)
        return self._texts[text]

    def guide_end(self, end, strength):
        """The guide's end among the steps this pass runs, as ComfyUI counts it."""
        try:
            import comfy.samplers
            measure = self.model.get_model_object("model_sampling").percent_to_sigma
            sigmas = comfy.samplers.KSampler(self.model, steps=self.steps, device="cpu", sampler=self.sampler,
                                             scheduler=self.scheduler, denoise=float(strength)).sigmas
        except Exception:
            return P.guide_end(end, strength)
        return P.guide_end(end, strength, measure, sigmas)

    def __call__(self, image, area, prompt, negative, strength, seed, guide=None):
        import nodes

        pad = P.context_padding(area, self.padding)
        piece, mask, box = P.crop(image, area, self.resolution, pad, 6.0)
        x0, y0, width, height = box
        shown = (piece.shape[1], piece.shape[0])
        if self.differential:
            given = P.soft_mask(area, self.levels, strength)[y0:y0 + height, x0:x0 + width]
            mask = (np.clip(cv2.resize(given, shown, interpolation=cv2.INTER_LINEAR),
                            0, 1) * 255).astype(np.uint8)
        pixels = torch.from_numpy(piece.astype(np.float32) / 255.0)[None]
        noise_mask = torch.from_numpy(mask.astype(np.float32) / 255.0).reshape(1, 1, *mask.shape)
        latent = {"samples": self.vae.encode(pixels[:, :, :, :3]), "noise_mask": noise_mask}
        positive, negative_c = self.conditioning(prompt), self.conditioning(negative)
        if guide is not None and self.control_net is not None:
            hint = cv2.resize(guide.image[y0:y0 + height, x0:x0 + width], shown, interpolation=cv2.INTER_LINEAR)
            hint = torch.from_numpy(hint.astype(np.float32) / 255.0)[None]
            net = _union(self.control_net, guide.kind) if self.union else self.control_net
            positive, negative_c = nodes.ControlNetApplyAdvanced().apply_controlnet(
                positive, negative_c, net, hint, guide.weight, 0.0, self.guide_end(guide.end, strength), vae=self.vae)
        sampled = nodes.common_ksampler(self.model, int(seed), self.steps, self.cfg, self.sampler, self.scheduler,
                                        positive, negative_c, latent, denoise=float(strength))[0]
        painted = self.vae.decode(sampled["samples"])
        if painted.dim() == 5:  # some VAEs give a batch of frames
            painted = painted.reshape(-1, *painted.shape[-3:])
        out = (painted[0, :, :, :3].detach().float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        return P.paste(image, out, area, box, 6.0)


class AnatomyFix(object):
    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _sampler_choices()
        return {"required": {
            "image": ("IMAGE",),
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "vae": ("VAE",),
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "The prompt the picture was made with."}),
            "negative": ("STRING", {"multiline": True, "default": "worst quality, low quality, bad anatomy, bad hands"}),
            "background": ("STRING", {"multiline": False, "default": "", "tooltip": (
                "What lies behind the erased place, and nothing else: sky, a wall, a sleeve.")}),
            "variants": ("INT", {"default": 4, "min": 1, "max": 12}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
            "steps": ("INT", {"default": 28, "min": 1, "max": 100}),
            "cfg": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.5}),
            "sampler_name": (samplers, {"default": "euler_ancestral" if "euler_ancestral" in samplers else samplers[0]}),
            "scheduler": (schedulers,),
            "resolution": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64, "tooltip": (
                "The size the worked area is enlarged to: 1024 for SDXL, 512 to 768 for SD 1.5.")}),
            "padding": ("INT", {"default": 48, "min": 0, "max": 512, "step": 8}),
        }, "optional": {
            # New inputs go here, at the end: a saved workflow keeps its widget values by
            # position, and anything put earlier would shift them.
            "control_net": ("CONTROL_NET", {"tooltip": "For the Guide set in the editor."}),
            "union_controlnet": ("BOOLEAN", {"default": True, "tooltip": (
                "The ControlNet is a union model (xinsir promax): it is told the guide's kind.")}),
            "differential_diffusion": ("BOOLEAN", {"default": False, "tooltip": (
                "Repaint each pixel as strongly as the strength map says (Differential Diffusion), "
                "so the drawn parts fade into the picture at their edges.")}),
            # Written by the editor: the whole job. Hidden on the node. Stays last.
            "layout": ("STRING", {"default": "", "multiline": False}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("variants", "draft", "mask")
    FUNCTION = "run"
    CATEGORY = "image/postprocessing"

    def run(self, image, model, clip, vae, prompt, negative, background, variants, seed, steps, cfg, sampler_name,
            scheduler, resolution, padding, control_net=None, union_controlnet=True, differential_diffusion=False,
            layout="", unique_id=None):
        frames, drafts, masks = [], [], []
        for (rgb, built), frame in zip(build_frames(image, layout, unique_id), image):
            area = built.levels > 0.02
            drafts.append(_tensor(built.draft / 255.0))
            masks.append(_tensor(area))
            if not built.plan():
                print("[Anatomy Fix] nothing to do: open the editor and mark what to fix")
                frames.append(frame[..., :3])
                continue
            if built.guide is not None and control_net is None:
                print("[Anatomy Fix] a Guide is set but no ControlNet is connected: the pass runs without it")
            inpaint = Pass(model, clip, vae, sampler_name, scheduler, steps, cfg, resolution, padding, control_net,
                           union_controlnet, levels=built.levels, differential=differential_diffusion)
            made = J.run(rgb, built, inpaint, count=variants, seed=seed, prompt=prompt, background=background,
                         negative=negative)
            for variant in made:
                frames.append(torch.from_numpy(variant.image.astype(np.float32) / 255.0))
            print("[Anatomy Fix] %d variants, best first: %s" % (len(made), ", ".join(
                "seed %d%s" % (v.seed, "" if v.tips is None and v.asymmetry is None else
                               " (%s)" % ("%d tips" % v.tips if v.tips is not None else "%.2f" % v.asymmetry))
                for v in made)))
        return (torch.stack(frames), torch.stack(drafts), torch.stack(masks))


class AnatomyFixDraft(object):
    """The draft alone, without a model pass: for an inpaint model, a detailer or a pass of
    your own. Opened in the same editor as Anatomy Fix."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
        }, "optional": {
            # Written by the editor: the whole job. Hidden on the node. Stays last.
            "layout": ("STRING", {"default": "", "multiline": False}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("draft", "mask", "strength")
    OUTPUT_TOOLTIPS = (
        "The picture with the tools applied, for the inpaint pass.",
        "Where the pass may change anything.",
        "How strongly each pixel may be repainted (0..1): the mask for Differential Diffusion at a denoise of 1.0.",
    )
    FUNCTION = "run"
    CATEGORY = "image/postprocessing"

    def run(self, image, layout="", unique_id=None):
        drafts, masks, levels = [], [], []
        for rgb, built in build_frames(image, layout, unique_id):
            if not built.plan():
                print("[Anatomy Fix] nothing to draft: open the editor and mark what to fix")
            drafts.append(_tensor(built.draft / 255.0))
            masks.append(_tensor(built.levels > 0.02))
            levels.append(_tensor(np.clip(built.levels, 0.0, 1.0)))
        return (torch.stack(drafts), torch.stack(masks), torch.stack(levels))


NODE_CLASS_MAPPINGS = {"AnatomyFix": AnatomyFix, "AnatomyFixDraft": AnatomyFixDraft}
NODE_DISPLAY_NAME_MAPPINGS = {"AnatomyFix": "Anatomy Fix", "AnatomyFixDraft": "Anatomy Fix Draft"}
