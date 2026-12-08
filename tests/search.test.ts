import { describe, expect, it } from 'vitest'
import { buildIndex, highlight, queryTerms, search, snippet } from '../src/lib/search'
import type { Card, Tag } from '../src/lib/types'

const strip = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()

const card = (id: string, title: string, answer: string, tags: string[] = [], domain = 'ML'): Card => ({
  id, file: 'f.md', domain, titleHtml: title, questionHtml: '', answerHtml: `<p>${answer}</p>`, tags, hash: id,
})

const tags: Record<string, Tag> = {
  transformer: { key: 'transformer', label: 'Transformer', category: 'topic' },
}

const cards = [
  card('kv-cache', 'What is the KV cache?', 'Stores keys and values of past tokens during decoding.', ['transformer'], 'LLM'),
  card('bias-variance', 'Explain the bias–variance tradeoff.', 'Underfitting vs overfitting; regularization reduces variance.'),
  card('dropout', 'How does dropout work?', 'Randomly zeroes activations; acts as regularization.'),
  card('cafe', 'Résumé of the café problem', 'Accents should not matter.'),
]
const index = buildIndex(cards, tags, strip)
const ids = (q: string) => search(index, q).map((r) => r.card.id)

describe('search', () => {
  it('returns nothing for an empty query', () => {
    expect(search(index, '   ')).toEqual([])
  })

  it('requires every term to match', () => {
    expect(ids('regularization')).toEqual(expect.arrayContaining(['bias-variance', 'dropout']))
    expect(ids('regularization dropout')).toEqual(['dropout'])
    expect(ids('regularization nonsense')).toEqual([])
  })

  it('ranks title hits above answer hits', () => {
    const extra = buildIndex([...cards, card('x', 'Regularization methods', 'n/a')], tags, strip)
    expect(search(extra, 'regularization').map((r) => r.card.id)[0]).toBe('x')
  })

  it('matches tag labels, domains and ids (with or without #)', () => {
    expect(ids('transformer')).toEqual(['kv-cache'])
    expect(ids('llm')).toEqual(['kv-cache'])
    expect(ids('#bias-variance')).toEqual(['bias-variance'])
  })

  it('ignores case and accents', () => {
    expect(ids('CAFE resume')).toEqual(['cafe'])
  })

  it('builds a highlighted snippet around the hit', () => {
    const [r] = search(index, 'decoding')
    expect(r.snippet.filter((s) => s.hit).map((s) => s.text)).toEqual(['decoding'])
  })

  it('previews the answer when only the title matched', () => {
    const [r] = search(index, 'kv')
    expect(r.snippet.map((s) => s.text).join('')).toContain('Stores keys')
  })
})

describe('highlight / snippet', () => {
  it('keeps original casing and marks every occurrence', () => {
    expect(highlight('Adam and adam', ['adam'])).toEqual([
      { text: 'Adam', hit: true },
      { text: ' and ', hit: false },
      { text: 'adam', hit: true },
    ])
  })

  it('escapes regex characters in terms', () => {
    expect(highlight('use f(x) here', queryTerms('f(x)')).find((s) => s.hit)?.text).toBe('f(x)')
  })

  it('trims long text to an excerpt with ellipses', () => {
    const long = `${'lorem '.repeat(40)}needle ${'ipsum '.repeat(40)}`
    const text = snippet(long, ['needle']).map((s) => s.text).join('')
    expect(text.startsWith('…')).toBe(true)
    expect(text.endsWith('…')).toBe(true)
    expect(text).toContain('needle')
    expect(text.length).toBeLessThan(180)
  })
})
