import { useEffect, useRef } from 'react'

import { inFrame, onHostMessage, tellHost } from './bridge'
import { Canvas } from './components/Canvas'
import { TOOLS, ToolRail, TopBar, VariantStrip } from './components/Bars'
import { SidePanel } from './components/SidePanel'
import { TooltipProvider } from './components/ui/controls'
import { close, hostOpened, openFile, redoMarks, removeSelected, setTool, start, undoMarks, useStore } from './store'

function typing(target: EventTarget | null) {
  const element = target as HTMLElement | null
  return !!element && (element.tagName === 'INPUT' || element.tagName === 'TEXTAREA' || element.isContentEditable)
}

function StatusLine() {
  const error = useStore((s) => s.error)
  const status = useStore((s) => s.status)
  if (!error && !status) return null
  return (
    <div className={error ? 'border-t bg-destructive/15 px-3 py-1.5 text-xs text-destructive' : 'border-t px-3 py-1.5 text-xs text-muted-foreground'}>
      {error || status}
    </div>
  )
}

function Empty() {
  const session = useStore((s) => s.session)
  const embedded = useStore((s) => s.embedded)
  const busy = useStore((s) => s.busy)
  const input = useRef<HTMLInputElement>(null)
  if (session) return null
  return (
    <div className="absolute inset-0 flex items-center justify-center">
      <div className="space-y-3 text-center text-sm text-muted-foreground">
        {busy ? <p>Opening the image…</p> : embedded ? <p>Open an image in the gallery first.</p> : <p>Open an image to fix.</p>}
        {!embedded && (
          <>
            <button className="rounded-md border px-3 py-1.5 text-foreground" onClick={() => input.current?.click()}>
              Choose a file
            </button>
            <input ref={input} type="file" accept="image/*" className="hidden" onChange={(e) => e.target.files?.[0] && void openFile(e.target.files[0])} />
          </>
        )}
      </div>
    </div>
  )
}

export default function App() {
  useEffect(() => {
    void start(inFrame)
    const stop = onHostMessage((message) => void hostOpened(message))
    tellHost({ type: 'AF_READY' })
    return stop
  }, [])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        if (typing(event.target)) {
          ;(event.target as HTMLElement).blur()
          return
        }
        close()
        return
      }
      if (typing(event.target)) return
      const ctrl = event.ctrlKey || event.metaKey
      if (ctrl && event.code === 'KeyZ') {
        event.preventDefault()
        if (event.shiftKey) redoMarks()
        else undoMarks()
        return
      }
      if (ctrl && event.code === 'KeyY') {
        event.preventDefault()
        redoMarks()
        return
      }
      if (event.key === 'Delete' || event.key === 'Backspace') {
        removeSelected()
        return
      }
      if (ctrl || event.altKey) return
      // event.code: the same keys whatever the keyboard layout.
      const tool = TOOLS.find((item) => item.key === event.code)
      if (tool) setTool(tool.id)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Outside the host (npm run dev), a file can be dropped on the page.
  useEffect(() => {
    const over = (event: DragEvent) => event.preventDefault()
    const drop = (event: DragEvent) => {
      event.preventDefault()
      const file = event.dataTransfer?.files?.[0]
      if (file && file.type.startsWith('image/')) void openFile(file)
    }
    window.addEventListener('dragover', over)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragover', over)
      window.removeEventListener('drop', drop)
    }
  }, [])

  return (
    <TooltipProvider delayDuration={300}>
      <div className="flex h-full flex-col bg-background text-foreground">
        <TopBar />
        <div className="flex min-h-0 flex-1">
          <ToolRail />
          <div className="relative flex min-w-0 flex-1 flex-col">
            <div className="relative flex min-h-0 flex-1">
              <Canvas />
              <Empty />
            </div>
            <VariantStrip />
            <StatusLine />
          </div>
          <SidePanel />
        </div>
      </div>
    </TooltipProvider>
  )
}
