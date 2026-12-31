import assert from 'node:assert/strict'
import test from 'node:test'

import { simplify } from '../src/strokes.ts'

type P = [number, number]

test('a stroke that ends where it began keeps its shape', () => {
  const circle = Array.from({ length: 41 }, (_, i): P => [100 + 50 * Math.cos((i * Math.PI) / 20), 100 + 50 * Math.sin((i * Math.PI) / 20)])
  const kept = simplify(circle, 0.75)
  assert.ok(kept.length > 8, `${kept.length} points`)
  assert.ok(Math.max(...kept.map((p) => p[0])) - Math.min(...kept.map((p) => p[0])) > 95)
  // Out and back over the same line: the far end stays.
  assert.deepEqual(simplify([[0, 0], [50, 0], [100, 0], [50, 0], [0, 0]], 0.75), [[0, 0], [100, 0], [0, 0]])
  assert.deepEqual(simplify([[0, 0], [50, 0.2], [100, 0]], 0.75), [[0, 0], [100, 0]])
})
