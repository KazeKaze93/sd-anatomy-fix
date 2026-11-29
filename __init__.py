"""ComfyUI entry point. A1111 / Forge / reForge load scripts/ instead and never import this."""
from .anatomy_fix import web
from .comfy_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# The page script that puts the "Open editor" button on the node. The editor's own files are
# served by a route (see web.register_aiohttp), not from this folder.
WEB_DIRECTORY = "./comfy_web"


class ComfyHost(web.Host):
    """ComfyUI: the model pass is the node's, run with the workflow's model; the editor only
    sets up the job. Its Guide lists the ControlNet models of the models folder."""

    name = "comfyui"

    def controlnets(self):
        try:
            import folder_paths
            return list(folder_paths.get_filename_list("controlnet"))
        except Exception:
            return []


try:
    from server import PromptServer
except ImportError:  # imported outside ComfyUI (tests): the node works, the editor has no server
    PromptServer = None
if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    web.register_aiohttp(PromptServer.instance.routes, ComfyHost())

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
