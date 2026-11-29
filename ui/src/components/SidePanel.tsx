import { Play, Square } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Field, Input, Section, Select, SliderField, SwitchField, Textarea, ToggleGroup } from '@/components/ui/controls'
import { isEmpty, runVariants, setLevels, setLook, setModel, setPrompts, setTools, stopRun, useStore } from '@/store'
import type { Preset } from '@/types'

const pct = (value: number) => `${Math.round(value * 100)}%`

function ToolSection() {
  const tool = useStore((s) => s.tool)
  const tools = useStore((s) => s.tools)
  if (tool === 'mask') {
    return (
      <Section title="Mask">
        <SliderField label="Brush" value={tools.brush} min={4} max={400} step={1} format={(v) => `${v}px`} onChange={(brush) => setTools({ brush })} />
        <SwitchField label="Eraser (or hold Alt)" checked={tools.erase} onChange={(erase) => setTools({ erase })} />
        <p className="text-xs text-muted-foreground">
          Paint over what is wrong. With bones placed, the painted area is painted over before the fingers are drawn; alone, it is just erased and repainted.
        </p>
      </Section>
    )
  }
  if (tool === 'bones' || tool === 'split') {
    return (
      <Section title={tool === 'bones' ? 'Bones' : 'Split'}>
        {tool === 'bones' && (
          <Field label="Preset">
            <ToggleGroup<Preset>
              value={tools.preset}
              onValueChange={(preset) => setTools({ preset })}
              items={[
                { value: 'finger', label: 'Finger' },
                { value: 'toe', label: 'Toe' },
              ]}
            />
          </Field>
        )}
        <SliderField
          label="Finger width"
          hint="Thickness at the base, in image pixels. Match a good finger nearby."
          value={tools.width}
          min={3}
          max={200}
          step={1}
          format={(v) => `${v}px`}
          onChange={(width) => setTools({ width })}
        />
      </Section>
    )
  }
  if (tool === 'fan') {
    return (
      <Section title="Fan of five">
        <Field label="Kind">
          <ToggleGroup
            value={tools.fanKind}
            onValueChange={(fanKind) => setTools({ fanKind })}
            items={[
              { value: 'hand', label: 'Hand' },
              { value: 'foot', label: 'Foot' },
            ]}
          />
        </Field>
        <Field label="Thumb side" hint="Seen from the start of the line towards its end.">
          <ToggleGroup
            value={tools.thumb}
            onValueChange={(thumb) => setTools({ thumb })}
            items={[
              { value: 'left', label: 'Left' },
              { value: 'right', label: 'Right' },
            ]}
          />
        </Field>
        <SliderField label="Spread" value={tools.spread} min={0} max={2.5} step={0.05} format={(v) => v.toFixed(2)} onChange={(spread) => setTools({ spread })} />
        <p className="text-xs text-muted-foreground">Five bones are laid out; adjust each with the Move tool.</p>
      </Section>
    )
  }
  if (tool === 'donor') {
    return (
      <Section title="Donor">
        <SwitchField label="Mirror" hint="Flip the copy across its own line: the other eye, the other earring." checked={tools.mirror} onChange={(mirror) => setTools({ mirror })} />
        <p className="text-xs text-muted-foreground">Three drags: outline the good fragment, drag along it base to tip, then drag where the copy goes.</p>
      </Section>
    )
  }
  return (
    <Section title="Move">
      <p className="text-xs text-muted-foreground">Drag the round handles. Click a mark to select it; Delete removes it. Drag empty space to pan.</p>
    </Section>
  )
}

function RunSection() {
  const options = useStore((s) => s.options)
  const model = useStore((s) => s.model)
  const prompts = useStore((s) => s.prompts)
  const draft = useStore((s) => s.draft)
  const run = useStore((s) => s.run)
  const marks = useStore((s) => s.marks)
  const busy = useStore((s) => s.busy)
  const limits = options?.limits ?? {}
  const running = !!run?.run && !run.done
  const hasBackground = draft?.plan.some((p) => p.role === 'background')
  const canRun = !!options?.canInpaint && !isEmpty(marks) && !busy

  return (
    <Section title="Model pass">
      <Field label="Prompt">
        <Textarea value={prompts.prompt} onChange={(e) => setPrompts({ prompt: e.target.value })} rows={3} />
      </Field>
      <Field label="Background" hint="What lies behind the erased place, and nothing else: sky, a wall, a sleeve. Empty: the prompt above, with hands kept out.">
        <Input value={prompts.background} placeholder={hasBackground ? 'e.g. sky, clouds' : 'used when something is erased'} onChange={(e) => setPrompts({ background: e.target.value })} />
      </Field>
      <Field label="Negative">
        <Textarea value={prompts.negative} onChange={(e) => setPrompts({ negative: e.target.value })} rows={2} />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Variants">
          <Input type="number" value={model.count} min={limits.count?.[0] ?? 1} max={limits.count?.[1] ?? 12} onChange={(e) => setModel({ count: Number(e.target.value) || 1 })} />
        </Field>
        <Field label="Seed" hint="-1: a random one; the variants take the seeds after it.">
          <Input type="number" value={model.seed} onChange={(e) => setModel({ seed: Number(e.target.value) })} />
        </Field>
        <Field label="Steps">
          <Input type="number" value={model.steps} onChange={(e) => setModel({ steps: Number(e.target.value) || 1 })} />
        </Field>
        <Field label="CFG">
          <Input type="number" step={0.5} value={model.cfg} onChange={(e) => setModel({ cfg: Number(e.target.value) || 1 })} />
        </Field>
      </div>
      {options && options.samplers.length > 0 && (
        <Field label="Sampler">
          <Select value={model.sampler} options={options.samplers} onValueChange={(sampler) => setModel({ sampler })} />
        </Field>
      )}
      <SliderField label="Resolution" hint="The side of the square the model works on around the mask." value={model.resolution} min={512} max={1536} step={64} format={(v) => `${v}px`} onChange={(resolution) => setModel({ resolution })} />

      {draft && (
        <div className="rounded-md border px-2.5 py-2 text-xs text-muted-foreground">
          {draft.plan.map((p, i) => (
            <div key={i}>
              {i + 1}. {p.role === 'background' ? 'Background' : 'Fix'} at {pct(p.strength)}
            </div>
          ))}
          {draft.expected !== null && <div>Variants are sorted by tip count; {draft.expected} expected.</div>}
        </div>
      )}
      {!options?.canInpaint && <p className="text-xs text-warning">The model pass is not available in this host.</p>}
      <div className="flex gap-2">
        {running ? (
          <Button className="flex-1" variant="secondary" onClick={() => void stopRun()}>
            <Square /> Stop ({run?.made ?? 0}/{run?.count ?? 0})
          </Button>
        ) : (
          <Button className="flex-1" disabled={!canRun} onClick={() => void runVariants()}>
            <Play /> Run {model.count} variant{model.count === 1 ? '' : 's'}
          </Button>
        )}
      </div>
    </Section>
  )
}

function LookSection() {
  const look = useStore((s) => s.look)
  const levels = useStore((s) => s.levels)
  return (
    <>
      <Section title="Draft" defaultOpen={false}>
        <SliderField label="Outline" hint="A drawn line around the fingers, in pixels: for anime and other line art. 0 for none." value={look.outline} min={0} max={6} step={0.25} format={(v) => (v ? `${v}px` : 'none')} onChange={(outline) => setLook({ outline })} />
        <SliderField label="Roundness" value={look.shading} min={0} max={1} step={0.05} format={pct} onChange={(shading) => setLook({ shading })} />
        <SliderField label="Surface light" hint="How much of the hand's own light and shadow shows on the drawn fingers." value={look.surface} min={0} max={1} step={0.05} format={pct} onChange={(surface) => setLook({ surface })} />
        <SliderField label="Crease depth" hint="How dark the Split crease is." value={look.depth} min={0} max={1} step={0.05} format={pct} onChange={(depth) => setLook({ depth })} />
      </Section>
      <Section title="Strength" defaultOpen={false}>
        <SliderField label="Drawn fingers" hint="Low keeps the count and place you drew; high lets the model redraw more." value={levels.drawn} min={0.1} max={0.9} step={0.05} format={pct} onChange={(drawn) => setLevels({ drawn })} />
        <SliderField label="Erased place" hint="High, so the shape of what was erased does not come back." value={levels.erased} min={0.3} max={1} step={0.05} format={pct} onChange={(erased) => setLevels({ erased })} />
        <SliderField label="Split" value={levels.split} min={0.1} max={0.9} step={0.05} format={pct} onChange={(split) => setLevels({ split })} />
        <SliderField label="Copy" value={levels.copy} min={0.1} max={0.9} step={0.05} format={pct} onChange={(copy) => setLevels({ copy })} />
      </Section>
    </>
  )
}

export function SidePanel() {
  return (
    <aside className="scroll-thin w-80 shrink-0 overflow-y-auto border-l bg-background">
      <ToolSection />
      <LookSection />
      <RunSection />
    </aside>
  )
}
