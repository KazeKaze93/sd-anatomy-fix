/** Image pixels, x then y. */
export type Point = [number, number]
export type Line = [Point, Point]

export interface MaskStroke {
  points: Point[]
  width: number
  erase: boolean
}

export type Preset = 'finger' | 'toe'

export interface BoneItem {
  id: string
  /** From the base (where it grows out of the hand) to the tip. */
  points: Point[]
  width: number
  preset: Preset
}

export interface CreaseItem {
  id: string
  /** From the web between the fingers to where they part. */
  points: Point[]
  width: number
}

export interface DonorItem {
  id: string
  /** The good fragment, outlined. */
  source: Point[]
  /** Along the good fragment, base to tip. */
  from: Line | null
  /** Where the copy goes, base to tip. */
  to: Line | null
  mirror: boolean
}

export interface Look {
  outline: number
  shading: number
  surface: number
  depth: number
}

export interface Levels {
  drawn: number
  erased: number
  split: number
  copy: number
  edge: number
}

export interface Model {
  steps: number
  cfg: number
  sampler: string
  resolution: number
  padding: number
  blur: number
  count: number
  seed: number
}

export interface Prompts {
  prompt: string
  background: string
  negative: string
}

/** What the server builds the draft from. */
export interface Job {
  mask: MaskStroke[]
  bones: Omit<BoneItem, 'id'>[]
  creases: Omit<CreaseItem, 'id'>[]
  donors: { source: Point[]; from: Line; to: Line; mirror: boolean }[]
  look: Look
  levels: Levels
}

export interface Settings {
  look: Look
  levels: Levels
  model: Model & { background?: string }
}

export interface Options {
  samplers: string[]
  canInpaint: boolean
  host: string
  settings: Settings
  defaults: { model: Model; look: Look; levels: Levels }
  limits: Record<string, [number, number]>
}

export interface SessionInfo {
  session: string
  width: number
  height: number
  name: string
  prompt: string
  negative: string
  history: number
  version: number
}

export interface PlannedPass {
  role: 'background' | 'subject'
  strength: number
  pixels: number
}

export interface DraftInfo {
  version: number
  plan: PlannedPass[]
  expected: number | null
}

export interface VariantRow {
  seed: number
  tips: number | null
  score: number
}

export interface RunState {
  run: string | null
  done?: boolean
  stopped?: boolean
  error?: string | null
  count?: number
  made?: number
  expected?: number | null
  variants?: VariantRow[]
}

export type ToolId = 'mask' | 'bones' | 'fan' | 'split' | 'donor' | 'move'

export interface ToolSettings {
  brush: number
  erase: boolean
  width: number
  preset: Preset
  fanKind: 'hand' | 'foot'
  thumb: 'left' | 'right'
  spread: number
  mirror: boolean
}

/** What the canvas shows under the marks. */
export type Showing = 'image' | 'draft' | 'levels' | 'variant'
