/** What a ComfyUI node keeps in its layout widget: the editor's marks and settings, and the
 * job built from them, which the node runs. */
export interface NodeState {
  marks?: unknown
  look?: unknown
  levels?: unknown
  gaze?: unknown
  guide?: unknown
  paint?: unknown
  job?: unknown
}

/** Messages from the host page: javascript/anatomy_fix.js in the A1111 family,
 * comfy_web/anatomy_fix.js in ComfyUI. */
export type HostMessage = {
  type: 'AF_INIT'
  theme: 'dark' | 'light'
  /** A1111 family: the image the gallery shows, and the tab it is in. */
  image?: { url: string; name: string }
  tab?: string
  /** ComfyUI: the node the editor is open for, and what it keeps. */
  node?: { id: string; state: NodeState }
}

/** Messages from this page to the host page. */
export type FrameMessage =
  | { type: 'AF_READY' }
  | { type: 'AF_CLOSE' }
  | { type: 'AF_TO_GALLERY'; session: string }
  | { type: 'AF_STATE'; state: NodeState }

export const inFrame = window.parent !== window

// The host serves this page itself: both sides have the same origin.
export function tellHost(message: FrameMessage) {
  if (inFrame) window.parent.postMessage(message, window.location.origin)
}

export function onHostMessage(handler: (message: HostMessage) => void) {
  const listener = (event: MessageEvent) => {
    if (event.origin !== window.location.origin || event.source !== window.parent) return
    const data = event.data as { type?: unknown } | null
    if (data && data.type === 'AF_INIT') handler(event.data as HostMessage)
  }
  window.addEventListener('message', listener)
  return () => window.removeEventListener('message', listener)
}
