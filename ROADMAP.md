# Roadmap

Stage 1 tested the main assumption on anime pictures: a rough draft along strokes keeps the finger count through an inpaint pass at 0.5, once the erased place gets a pass of its own. Realistic pictures are not tested yet.

## Stages

- [x] **0. Repository skeleton.** README, roadmap, license.
- [x] **1. Bones prototype** (preset "finger"), no interface, on 2-3 images. It answers the main open question: how rough can the draft be for the model to turn it into a hand at denoise 0.4-0.5? The risk is higher on realism and lower on anime.
- [x] **2. Core for fingers and toes:** mask, Bones, Erase (small), Split, Donor (copy), model pass, Variants with tip count.
- [x] **3. Editor.**
- [x] **4. Eyes:** Donor (mirror), Template (eye), gaze direction, Variants by symmetry.
- [x] **5. Paired details, teeth, ears, feet:** on the same Donor and Template. Feet use the toe preset and the foot fan of Bones; ears and paired details use Donor with Mirror or Copy again; teeth have a Template of their own.
- [x] **6. Guide** (ControlNet).
- [x] **7. Limbs:** Bones with a joint, Erase (large).
- [x] **8. 3D** (the most expensive, last).
- [x] **9. ComfyUI node, documentation, release.** Released as 0.1.0.

## Pipeline

- [x] Mask: the user outlines the area
- [x] Draft: drawn by the chosen tool
- [x] Model pass: img2img inpaint over the mask with the loaded checkpoint
- [x] Variants: several results per run, pick the best

## Tools and presets

The number in brackets is the stage where the item is planned.

### Bones

Tapered drafts along the user's bone strokes, in a color sampled nearby (skin or fabric), with the lighting of the surface, with an outline for anime. No dependencies.

- [x] Finger (1, 2)
- [x] Toe (2)
- [x] Two-segment limb with a joint (7)
- [x] Fan of five: hand, foot (2)

### Erase

Removes what should not be there. No dependencies.

- [x] Small area: fill with the surrounding surface (2)
- [x] Large area: model pass at high denoise over the erased place (7)

### Split

Separates fused parts. No dependencies.

- [x] Dividing line: crease shadow along the line (2)

### Donor

A good fragment from the same image replaces the bad one, matched in size and tilt. No dependencies.

- [x] Copy (2)
- [x] Copy again: one fragment to several places, for a row of buttons (5)
- [x] Mirror: front-facing eyes and paired details (4, 5); checked on eyes, paired details are stage 5

### Template

Drawn from points. No dependencies.

- [x] Eye: two corners and the iris circle; iris, pupil and highlight colored from the healthy eye (4)
- [x] Gaze direction handle: shifts the irises of both eyes together (4)
- [x] Teeth: an open mouth from its corners and lips; a white band or single teeth (5)

### Guide

The same Bones and Template drafts rendered as a ControlNet guide. Needs ControlNet.

- [x] Depth (6)
- [x] Skeleton (6)
- [x] Outline (6)

### 3D

A 3D model with ready poses and bendable joints placed over the image; depth and outline are taken from it. Needs ControlNet and 3D in the editor.

- [x] Hand (8)
- [x] Foot (8)
- [ ] Mannequin (later)

### Variants

N results per run, sorted without neural networks. A hint, not a judge. No dependencies.

- [x] Tip count: skin in the mask by color, skeleton of the blob, end points compared with the number of strokes (2)
- [x] Symmetry: one eye mirrored and compared with the other (4)
- [x] Likeness: a copy compared with its fragment (5)

## Interface

- [x] Live preview of the draft before the model runs
- [x] One set of strokes shared by Bones and Guide, switching without redrawing
- [x] ControlNet tools disabled when ControlNet is missing, with a note on what to install
- [x] Default tool: Bones

## Hosts

- [x] AUTOMATIC1111 / Forge / reForge extension (checked on reForge)
- [x] ComfyUI node (9)
- [x] ComfyUI: a Draft node (the draft, the mask and the strength map, no pass) and Differential Diffusion in the node's pass
- [x] Soft edges in the A1111 family: the pass repaints by the strength map with the host's soft inpainting (checked on reForge)
