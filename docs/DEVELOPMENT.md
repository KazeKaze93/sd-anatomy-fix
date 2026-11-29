# Development

## Python

The core is plain Python 3.9+ with numpy, OpenCV and Pillow. Keep it 3.9-compatible: `List`, `Dict`, `Optional` from `typing`, no `X | Y`, no `match`.

Tests run without a host and without a GPU:

```
python -m unittest discover -s tests -v
```

`tests/test_comfy.py` checks the node's reading of the layout when torch is installed and skips it otherwise; run the suite with ComfyUI's Python to include it.

## The editor

Node 20.19+ is needed only to build the editor. Users install with `git clone` and have no Node, so **`ui/dist` is committed with the sources**: build before committing a change to `ui/src`.

```
cd ui
npm ci
npm run build
```

The build writes fixed file names (`assets/index.js`, `assets/index.css`); the server adds a cache buster to them on every request. A browser that still shows an old editor after an update needs a hard refresh (Ctrl+F5).

## Trying the editor without a host

`dev/serve.py` serves the same routes with a stand-in host:

```
python dev/serve.py --port 7871 --image some.png
```

Open `http://127.0.0.1:7871/anatomy_fix/ui` and drop an image on the page. The model pass is faked (the area is darkened a little); with `--comfy http://127.0.0.1:8198` it runs on a ComfyUI instance through `dev/comfy.py`. With `--image`, that picture is also kept as the image of a ComfyUI node "1", for trying the editor's node mode.

`dev/bones_demo.py` draws a Bones draft from a JSON of strokes; `dev/comfy.py` runs txt2img and the passes on a ComfyUI instance from the command line.

## Checking in a host

- **reForge, beside a running instance.** Start a second instance on its own port with its own settings files, and keep it off the user's outputs and prompt history: `launch.py --port 7861 --no-prompt-history --always-offload-from-vram --ui-settings-file <copy> --ui-config-file <copy>`. Next to another SDXL instance on 16 GB of VRAM a pass is slow (the cards fill and the host offloads).
- **ComfyUI, without touching its custom nodes.** `main.py --port 8198 --disable-all-custom-nodes` with its own user, input, output and temp folders; load the node with `--whitelist-custom-nodes` once the folder is in `custom_nodes`, or run it in-process with ComfyUI's Python.

Run model passes only when the GPU is otherwise idle.

## Adding a node input

A saved ComfyUI workflow keeps its widget values by position. New inputs go at the end of `optional`, before `layout`, which stays last.

## Pictures

Pictures for tests, docs and posts are decent (no NSFW), made for the purpose, and kept out of the repository unless they are documentation images.
