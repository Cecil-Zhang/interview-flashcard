import { describe, expect, it } from 'vitest'
import { buildQueue, orderNewCards } from '../src/lib/picker'
import type { Card, Tag } from '../src/lib/types'

const card = (id: string, file: string, tags: string[] = []): Card => ({
  id,
  file,
  domain: file,
  titleHtml: id,
  questionHtml: '',
  answerHtml: '',
  tags,
  hash: id,
})

const tags: Record<string, Tag> = {
  'must-know': { key: 'must-know', label: 'Must know', category: 'priority', weight: 2 },
}

const cards = [
  ...Array.from({ length: 20 }, (_, i) => card(`a${i}`, 'a.md')),
  ...Array.from({ length: 20 }, (_, i) => card(`b${i}`, 'b.md')),
  card('b-must', 'b.md', ['must-know']),
]

const day1 = new Date(2026, 10, 30, 9).getTime()
const day1Later = new Date(2026, 10, 30, 22).getTime()
const day2 = new Date(2026, 11, 1, 9).getTime()

describe('orderNewCards', () => {
  it('puts higher-weight cards first', () => {
    expect(orderNewCards(cards, tags, day1)[0].id).toBe('b-must')
  })

  it('is stable within a day and changes across days', () => {
    const ids = (now: number) => orderNewCards(cards, tags, now).map((c) => c.id)
    expect(ids(day1Later)).toEqual(ids(day1))
    expect(ids(day2)).not.toEqual(ids(day1))
  })

  it('mixes files and shuffles within a file', () => {
    const ordered = orderNewCards(cards, tags, day1).slice(1)
    const firstTen = ordered.slice(0, 10).map((c) => c.file)
    expect(new Set(firstTen).size).toBe(2)
    const aOrder = ordered.filter((c) => c.file === 'a.md').map((c) => c.id)
    expect(aOrder).not.toEqual(cards.filter((c) => c.file === 'a.md').map((c) => c.id))
  })

  it('is used by buildQueue for fresh cards', () => {
    const q = buildQueue(cards, new Map(), tags, [], 5, day1)
    expect(q.fresh.map((c) => c.id)).toEqual(orderNewCards(cards, tags, day1).slice(0, 5).map((c) => c.id))
  })
})
