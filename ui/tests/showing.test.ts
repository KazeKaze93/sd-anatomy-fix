import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import { isResult, marksShown } from '../src/showing.ts'

test('a variant is shown clean; the marks are there on the image and the draft', () => {
  assert.equal(marksShown('variant-7', false), false)
  assert.equal(marksShown('image', false), true)
  assert.equal(marksShown('draft', false), true)
  assert.equal(marksShown('levels', false), false)
  assert.equal(marksShown('guide', false), false)
  assert.equal(marksShown('image', true), false)
  assert.ok(isResult('variant-0') && !isResult('draft'))
})

test('the canvas asks that rule, and a tool taken up leaves the variant', () => {
  const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), 'utf8')
  assert.match(read('components/Canvas.tsx'), /const showMarks = marksShown\(which, hideMarks\)/)
  assert.match(read('store.ts'), /showing === 'variant' \? \{ showing: 'image' as const \} : \{\}/)
})
