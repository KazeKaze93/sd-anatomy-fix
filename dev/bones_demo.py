"""Draw a Bones draft from a description, without the host.

    python dev/bones_demo.py IMAGE SPEC.json OUT_DIR

SPEC.json:
    {
      "preset": "finger",          # or "toe"
      "width": 22,                 # finger thickness at the base, pixels
      "outline": 0,                # outline width for line art, pixels; 0 for none
      "shading": 0.6, "surface": 0.5,
      "color": null,               # [r, g, b] or null to sample it
      "mask": [[x, y], ...],       # outline of the bad area; omit to draw only
      "bones": [[[x, y], [x, y]], ...]   # base first, tip last
    }

"drawn" and "erased" (default 0.5 and 0.85) set strength.png: the denoise per pixel for a
Differential Diffusion pass.

Writes draft.png (what goes to the model), mask.png (where the model may paint),
erased.png (what was painted over: the background pass),
overlay.png (the strokes over the source) and sheet.png (the three side by side).
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anatomy_fix import bones as B  # noqa: E402


def main(image_path, spec_path, out_dir):
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    bones = B.bones_from(spec)
    mask = B.polygon_mask(rgb.shape, spec["mask"]) if spec.get("mask") else None
    color = tuple(spec["color"]) if spec.get("color") else None
    drafted = B.draft(rgb, bones, mask, color=color, outline=float(spec.get("outline", 0)),
                      shading=float(spec.get("shading", 0.6)), surface=float(spec.get("surface", 0.5)),
                      erase=bool(spec.get("erase", True)))
    area = B.blend_mask(rgb.shape, bones, mask)
    over = B.overlay(rgb, bones, mask)
    strength = B.strength_map(rgb.shape, bones, mask, float(spec.get("drawn", 0.5)), float(spec.get("erased", 0.85)))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    Image.fromarray((strength * 255).round().astype(np.uint8)).save(os.path.join(out_dir, "strength.png"))
    Image.fromarray(B.erased_area(rgb.shape, bones, mask).astype(np.uint8) * 255).save(os.path.join(out_dir, "erased.png"))
    Image.fromarray(drafted).save(os.path.join(out_dir, "draft.png"))
    Image.fromarray(area.astype(np.uint8) * 255).save(os.path.join(out_dir, "mask.png"))
    Image.fromarray(over).save(os.path.join(out_dir, "overlay.png"))
    shown = drafted.copy()
    shown[area] = (0.75 * shown[area] + 0.25 * np.array([255, 0, 255])).astype(np.uint8)
    Image.fromarray(np.concatenate([over, drafted, shown], axis=1)).save(os.path.join(out_dir, "sheet.png"))
    print("bones %d, mask %s, blend area %d px -> %s" % (len(bones), "yes" if mask is not None else "no",
                                                       int(area.sum()), out_dir))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
