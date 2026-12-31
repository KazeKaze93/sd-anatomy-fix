# Anatomy Fix (`sd-anatomy-fix`)

ADetailer finds an area by itself and regenerates it. Anatomy Fix does the opposite: you mark the spot and say what should be there, and the model only blends it in.

> **Version 0.3.0.** A place painted over with the Mask and nothing else is now repainted by your prompt; before, it was erased and your prompt was not used. Erasing is a choice of its own next to it. The palm behind drawn fingers stays, and a Guide now acts during the pass at any strength. Since 0.2.0: Soft edges (the pass repaints each pixel by the strength map: soft inpainting in the A1111 family, Differential Diffusion in ComfyUI) and the **Anatomy Fix Draft** node for a pass of your own. Since 0.1.0: Bones (fingers, toes, limbs with a joint), Erase (small and large), Split, Donor (copy, mirror, several copies of one fragment), the fan preset, the eye and teeth Templates, the gaze, Guide (ControlNet: depth, skeleton, outline), the 3D hand and foot, and Variants ranked by tip count, eye symmetry or likeness of copies. Checked on reForge and ComfyUI with anime pictures; see [Known limitations](#known-limitations) and [ROADMAP.md](ROADMAP.md).

![Fixes, before and after: a misshapen button, teeth](docs/images/hero.jpg)

An extension for AUTOMATIC1111 / Forge / reForge and a node for ComfyUI that fixes the anatomy and detail mistakes of image models by hand.

New to it? The step-by-step guide to every tool: [Anatomy Fix: the complete guide](https://civitai.com/articles/40177) on Civitai.

## The idea

Image models get anatomy wrong in predictable ways, and regenerating the area usually gives a different mistake instead of a correct hand. Finding the problem is not the hard part, and neither is generation. The hard part is what to put inside the mask so that the model cannot get the count, the position and the symmetry wrong.

So there are no detectors here (no YOLO, no MediaPipe). You outline the problem area and choose a tool. The tool draws a rough draft into the mask: five tapered fingers where you drew five strokes, an iris where you placed it, a copy of the good earring where the bad one is. Then the checkpoint you already have loaded runs an inpaint pass over the mask at moderate denoise and turns the draft into part of the picture.

## What it fixes

- Extra, fused or missing fingers and toes.
- Extra or twisted limbs.
- Mismatched eyes.
- Crooked teeth and ears.
- Paired details of clothing and gear that do not match: buttons, straps, earrings, epaulettes.

## Pipeline

1. **Mask.** You outline the area. Painted over and nothing more, it is mended: the model repaints what is there by your prompt.
2. **Draft.** The tool you picked draws it.
3. **Model pass.** img2img inpaint over the mask with the loaded checkpoint.
4. **Variants.** Several results per run; you pick the best.

## Tools

The interface is built from general tools with presets, not from modes "for fingers" or "for eyes". The same tool fixes different body parts. All tools below are planned; you choose which one to apply. The default tool is Bones.

| Tool | Presets | What it does | Needs |
|---|---|---|---|
| **Bones** | finger; toe; two-segment limb with a joint; fan of five (hand, foot) | You draw bone strokes. The script draws tapered drafts along them in a color sampled nearby (skin or fabric), with the lighting of the surface, and with an outline for anime. The count and the positions come from your strokes. | Nothing |
| **Mask** | mend; erase | **Mend** repaints the painted place by your prompt, starting from what is there (strength 0.75). Paint the whole hand rather than one bad finger, and say what it is: *open hand, palm, five fingers*. **Erase** takes the place away: it is filled with the surrounding surface, and the background is painted over the fill. The prompt is not used there; name what lies behind it in Background. Under bones or a 3D hand the old part is painted over, and the new one is painted together with what is behind it, by Prompt and Background both; the palm behind the drawn fingers stays. Under a copy the mask makes room for it. | Nothing |
| **Split** | dividing line | For fused parts: draws a crease shadow along the line. | Nothing |
| **Donor** | copy; mirror | Takes a good fragment from the same image (a finger, an eye, a button, an earring) and puts it in place of the bad one, matching size and tilt. Mirror is for front-facing eyes and paired details. | Nothing |
| **Template** | eye; teeth | Drawn from points: two corners and the iris circle. Iris, pupil and highlight take their color from the healthy eye. A separate "gaze direction" handle shifts the irises of both eyes together. | Nothing Teeth: an open mouth from its corners and the inner edges of the lips; the upper row (and the lower, when asked) as one white band or as single teeth. |
| **Guide** | depth; skeleton; outline | The same Bones and Template marks, rendered as a guide image for ControlNet: fingers as cylinders (depth), a hand in the OpenPose style (skeleton), or the edges of the drawn parts with the picture's own edges around them (outline). Only the pass with the drawn parts in it follows it. | ControlNet built into Forge / reForge |
| **3D** | hand; foot | A hand or a foot built in 3D from a rounded palm (sole) and capsules for the fingers (toes), with poses (open, relaxed, fist, point, peace, thumbs up, grip; flat, curled, spread), a bend for each finger, spread, turn and tilt. Placed by a line from the wrist to the middle fingertip, it is drawn as the draft in the skin's color and, with a Guide, as its depth, skeleton or outline. No 3D library: it is rasterized by the extension itself. A mannequin may come later. | Nothing; ControlNet for its guides |
| **Variants** | tip count; symmetry | N results per run, sorted without neural networks. Tip count: skin inside the mask is found by color, the blob is skeletonized, and the number of end points is compared with the number of strokes. Symmetry: one eye is mirrored and compared with the other. This is a hint, not a judge. | Nothing |

Planned interface behavior:

- Live preview of the draft before the model runs.
- One set of strokes shared by Bones and Guide; switching between them does not require redrawing.
- Tools that need ControlNet are disabled when it is missing and say what to install.

## Known limitations

- **Mirror for eyes works front-facing only.** In three-quarter and profile views the far eye is narrower and smaller; use Template there.
- **The eye Template is a plain drawn eye.** At the default strength (0.5) the model pass turns it into an eye in the picture's style and keeps its shape, the place of the iris and the gaze; at lower strengths more of the plain drawing stays. The lids and the iris size must be set to match the healthy eye. Name the eye color in the prompt, or the pass may change it. Where a healthy eye exists and the face is seen from the front, Donor with Mirror gives a closer match.
- **Mend alone does not count fingers.** With the same prompt it gave five fingers in about half of the variants; a 3D hand laid over the painted place gave five in all twenty of one run. When the count matters, lay the hand.
- **Limbs are the riskiest part, and it depends on the checkpoint.** A raised arm painted over and drawn hanging came out clean in most variants with one SDXL checkpoint and in none with an Anima one, where the old arm turned into a board or a cloth. Mask only the arm, name what is behind it, and pick among the variants: there is no tip count to rank limbs by. Pick the limb's color when it is a sleeve: the sample next to the stroke is often skin or background.
- **Small areas (tens of pixels) fix poorly** with any approach.
- **Wrong number of fingers again and again: lay a figure over it.** Bones or the 3D hand over a painted hand gave the right number of fingers far more often than any prompt did.
- **Mend by the prompt alone is a throw of the dice.** On drawn pictures with a whole hand painted over and a full description about two thirds of the results were right; with two or three words, or with only the spare finger painted, far fewer. Above a strength of about 0.9 the model draws something of its own. When it does not come out, draw the fingers with Bones.
- **Erase is for small things on a plain background.** Tried on five places with two checkpoints, it left a smear, stubs of fingers or bushes at every strength; the default is now 0.3, which adds the least of its own. To take a whole object away, a removal model (LaMa) does it far better: a host can hand one in (`Host.filler`), the A1111 family and ComfyUI hosts here have none. The run fills the place with pieces of the picture around it: on cloth and skin that mostly holds, while an extra finger erased over a street left a scrap of the wrong thing at its root in most tries. Over sky or a plain wall it works; over a busy background, redraw the group of fingers with Bones in a tight mask instead of erasing one.
- **Small details need room around them.** A button or an earring is shown to the model in a square of at least 320 pixels of the picture, so that it sees the coat or the ear around it; in a tighter square it paints what the prompt names (a face, skin) into the patch. Outline a donor fragment tightly: what lies around it inside the outline comes along.
- **Ranking paired details is a weak hint.** The copy and its fragment sit on different backgrounds (hair by one ear, skin by the other), and the likeness is judged in gray: a copy in a slightly different color can come out on top.
- **Guide needs Forge or reForge for now.** It uses their built-in ControlNet; with AUTOMATIC1111 and its ControlNet extension the Guide is shown as not available. Up to 0.2.0 a guide set to end before the last step was over before a pass at the default strength of 0.5 began, so it changed nothing; since 0.3.0 its end is counted among the steps the pass runs. At 0.75 a depth guide kept the fingers solid where they came out half transparent without one. A ControlNet model takes about 2.5 GB of VRAM more.
- **The 3D model has one set of proportions.** Its fingers are shorter and spread less than many drawn hands; it is placed by a line and posed, not fitted to the old hand. Paint the whole old hand with the mask, say what the hand is in Prompt and what lies behind it in Background. Hand and background are painted together at 60% (`Drawn over a painted place` under Strength): at 50% a blot of the fill stayed around the hand, at 70% the hand could move away or grow a finger. Words for things in the background can land on the palm: with "orange leaves" a leaf did now and then. Pick among the variants. A pose with bent fingers held only partly at strength 0.75: the open hand came through best.
- **No guarantee.** This raises the odds of a good result. It is not a deterministic edit.

## Install

**AUTOMATIC1111 / Forge / reForge.** Extensions > Install from URL, or clone into `extensions/`:

```
git clone https://github.com/KazeKaze93/sd-anatomy-fix extensions/sd-anatomy-fix
```

Restart the WebUI. A hand icon appears in the row of tools under Generate, and a ✋ button under the gallery: both open the editor on the image the gallery shows. **To gallery** puts the chosen variant back, **Save** saves it the way the WebUI saves its own images. The Guide uses the ControlNet built into Forge and reForge and its models in `models/ControlNet`; a union model (xinsir promax) covers depth, skeleton and outline. **Soft edges** (under Model pass, where the host has soft inpainting: AUTOMATIC1111 1.8+, Forge, reForge) repaints each pixel as strongly as the Strength view shows, so the drawn parts fade into the picture instead of ending at the edge of a patch.

**ComfyUI.** Clone into `custom_nodes/` and restart. Add **Anatomy Fix** (image/postprocessing) after VAE Decode and connect the image, the checkpoint's model, CLIP and VAE, the prompt the picture was made with, and, for a Guide, a ControlNet. Queue the workflow once, so the node has the image; then **Open editor** on the node, mark what to fix and close it. The editor keeps everything in the node: queue the workflow again and the node runs the passes. It returns the variants best first, the draft, and the mask of the worked area. Turn on **differential_diffusion** and each pixel is repainted as strongly as the strength map says, so the drawn parts fade into the picture at their edges.

To use an inpaint model or a detailer of your own, add **Anatomy Fix Draft** instead: it opens the same editor and runs no pass. It returns the draft, the mask, and the strength map (how strongly each pixel may be repainted), which works as the mask of a Differential Diffusion pass at a denoise of 1.0.

## Hosts and stack

- AUTOMATIC1111 / Forge / reForge (extension) and ComfyUI (node), one repository. Developed and checked on reForge and ComfyUI; AUTOMATIC1111 and Forge are expected to work but are not tested yet.
- Core in Python with no dependency on the host: RGB uint8 in, RGB uint8 out. Only numpy, opencv and Pillow, which both hosts already ship.
- Interface in React + TypeScript + Tailwind + shadcn/ui, served by the extension as a page in an iframe over the host page. No Gradio tab.
- How it is built: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Working on it: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## License

[AGPL-3.0](LICENSE)
