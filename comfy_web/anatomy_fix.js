// ComfyUI side of Anatomy Fix: an "Open editor" button on the node. The editor is the same page
// the A1111 family shows (ui/), in a window over ComfyUI. The node is the memory: the page reads
// the node's layout widget on opening and writes every change back, so the next run of the
// workflow works on what the editor shows.
import { app } from "../../scripts/app.js";

const NODE_TYPES = ["AnatomyFix", "AnatomyFixDraft"]; // both open the same editor
const PAGE = "/anatomy_fix/ui";
const LAYOUT = "layout";
const BUTTON = "Open editor";

let overlay = null;
let frame = null;
let ready = false;
let current = null; // the node the editor is open for

function widget(node, name) {
    return (node.widgets || []).find((entry) => entry.name === name);
}

/** What the node holds: the editor's state as it last wrote it. */
function stateOf(node) {
    try {
        const data = JSON.parse(widget(node, LAYOUT)?.value || "{}");
        return data && typeof data === "object" ? data : {};
    } catch {
        return {};
    }
}

function applyState(node, state) {
    const entry = node && widget(node, LAYOUT);
    if (!entry || !state) return;
    const value = JSON.stringify(state);
    if (entry.value === value) return;
    entry.value = value;
    entry.callback?.(value);
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
}

function send() {
    if (!frame?.contentWindow || !ready || !current) return;
    frame.contentWindow.postMessage(
        { type: "AF_INIT", theme: "dark", node: { id: String(current.id), state: stateOf(current) } },
        window.location.origin,
    );
}

function close() {
    if (overlay) overlay.style.display = "none";
    current = null;
}

function build() {
    overlay = document.createElement("div");
    overlay.id = "anatomy-fix-overlay";
    overlay.style.cssText = "position:fixed;inset:0;z-index:10000;background:rgba(0,0,0,0.6);display:none;";
    frame = document.createElement("iframe");
    frame.title = "Anatomy Fix";
    frame.style.cssText =
        "position:absolute;inset:12px;width:calc(100% - 24px);height:calc(100% - 24px);" +
        "border:1px solid rgba(128,128,128,0.4);border-radius:10px;background:#111317;";
    overlay.appendChild(frame);
    document.body.appendChild(overlay);

    window.addEventListener("message", (event) => {
        if (event.source !== frame.contentWindow || event.origin !== window.location.origin) return;
        const data = event.data || {};
        if (data.type === "AF_READY") {
            ready = true;
            send();
        } else if (data.type === "AF_CLOSE") {
            close();
        } else if (data.type === "AF_STATE") {
            applyState(current, data.state);
        }
    });
    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && overlay.style.display !== "none") close();
    });
}

function open(node) {
    if (!overlay) build();
    current = node;
    ready = false;
    frame.src = `${PAGE}?t=${Date.now()}`; // each opening starts clean, with this node's image
    overlay.style.display = "block";
}

/** The layout widget holds JSON written by the editor: it is kept and saved, but not shown. */
function hide(entry) {
    if (!entry) return;
    entry.hidden = true;
    entry.computeSize = () => [0, -4];
    if (entry.options) entry.options.hidden = true;
}

app.registerExtension({
    name: "sd-anatomy-fix.editor",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_TYPES.includes(nodeData.name)) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            hide(widget(this, LAYOUT));
            if (!widget(this, BUTTON)) {
                const button = this.addWidget("button", BUTTON, null, () => open(this));
                button.serialize = false;
                button.options = { ...(button.options || {}), serialize: false };
            }
            return result;
        };
    },
});
