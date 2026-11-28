# Roadmap

Nothing in this document has been tested yet. Stage 1 exists to test the main assumption before anything else is built.

## Stages

- [x] **0. Repository skeleton.** README, roadmap, license.
- [ ] **1. Bones prototype** (preset "finger"), no interface, on 2-3 images. It answers the main open question: how rough can the draft be for the model to turn it into a hand at denoise 0.4-0.5? The risk is higher on realism and lower on anime.
- [ ] **2. Core for fingers and toes:** mask, Bones, Erase (small), Split, Donor (copy), model pass, Variants with tip count.
- [ ] **3. Editor.**
- [ ] **4. Eyes:** Donor (mirror), Template (eye), gaze direction, Variants by symmetry.
- [ ] **5. Paired details, teeth, ears, feet:** on the same Donor and Template.
- [ ] **6. Guide** (ControlNet).
- [ ] **7. Limbs:** Bones with a joint, Erase (large).
- [ ] **8. 3D** (the most expensive, last).
- [ ] **9. ComfyUI node, documentation, release.**

## Pipeline

- [ ] Mask: the user outlines the area
- [ ] Draft: drawn by the chosen tool
- [ ] Model pass: img2img inpaint over the mask with the loaded checkpoint
- [ ] Variants: several results per run, pick the best

## Tools and presets

The number in brackets is the stage where the item is planned.

### Bones

Tapered drafts along the user's bone strokes, in a color sampled nearby (skin or fabric), with the lighting of the surface, with an outline for anime. No dependencies.

- [ ] Finger (1, 2)
- [ ] Toe (2)
- [ ] Two-segment limb with a joint (7)
- [ ] Fan of five: hand, foot (2)

### Erase

Removes what should not be there. No dependencies.

- [ ] Small area: fill with the surrounding surface (2)
- [ ] Large area: model pass at high denoise over the erased place (7)

### Split

Separates fused parts. No dependencies.

- [ ] Dividing line: crease shadow along the line (2)

### Donor

A good fragment from the same image replaces the bad one, matched in size and tilt. No dependencies.

- [ ] Copy (2)
- [ ] Mirror: front-facing eyes and paired details (4, 5)

### Template

Drawn from points. No dependencies.

- [ ] Eye: two corners and the iris circle; iris, pupil and highlight colored from the healthy eye (4)
- [ ] Gaze direction handle: shifts the irises of both eyes together (4)

### Guide

The same Bones and Template drafts rendered as a ControlNet guide. Needs ControlNet.

- [ ] Depth (6)
- [ ] Skeleton (6)
- [ ] Outline (6)

### 3D

A 3D model with ready poses and bendable joints placed over the image; depth and outline are taken from it. Needs ControlNet and 3D in the editor.

- [ ] Hand (8)
- [ ] Foot (8)
- [ ] Mannequin (later)

### Variants

N results per run, sorted without neural networks. A hint, not a judge. No dependencies.

- [ ] Tip count: skin in the mask by color, skeleton of the blob, end points compared with the number of strokes (2)
- [ ] Symmetry: one eye mirrored and compared with the other (4)

## Interface

- [ ] Live preview of the draft before the model runs
- [ ] One set of strokes shared by Bones and Guide, switching without redrawing
- [ ] ControlNet tools disabled when ControlNet is missing, with a note on what to install
- [ ] Default tool: Bones

## Hosts

- [ ] AUTOMATIC1111 / Forge / reForge extension
- [ ] ComfyUI node (9)
