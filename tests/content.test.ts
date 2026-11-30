import { describe, expect, it } from 'vitest'
import fs from 'node:fs'
import { SCHEDULER_FILE, assignIds, buildContentFromSources, parseCardFile, parseSchedulerConfig, parseTags } from '../scripts/content.ts'
import { DEFAULT_SCHEDULER } from '../src/lib/scheduler.ts'

const TAGS = `
topic-a: { label: A, category: topic }
child: { category: topic, parent: topic-a }
co: { category: company }
`

const FILE = `---
domain: Test Domain
tags: [topic-a]
---
# Title (ignored)

## First question? {#first}
<!-- tags: co | difficulty: hard -->

Extra context.

### Answer
Answer one.

## Second question
### Answer
\`\`\`md
## not a heading
### Answer
\`\`\`
`

describe('parseCardFile', () => {
  it('splits cards, reads meta and keeps fenced code intact', () => {
    const f = parseCardFile(FILE, 'x.md')
    expect(f.domain).toBe('Test Domain')
    expect(f.defaultTags).toEqual(['topic-a'])
    expect(f.cards).toHaveLength(2)
    const [a, b] = f.cards
    expect(a.explicitId).toBe('first')
    expect(a.meta).toEqual({ tags: 'co', difficulty: 'hard' })
    expect(a.question).toBe('Extra context.')
    expect(a.answer).toBe('Answer one.')
    expect(b.explicitId).toBeUndefined()
    expect(b.answer).toContain('## not a heading')
  })

  it('reports line numbers in the original file', () => {
    const f = parseCardFile(FILE, 'x.md')
    const lines = FILE.split('\n')
    expect(lines[f.cards[0].line]).toMatch(/^## First question/)
    expect(lines[f.cards[1].line]).toMatch(/^## Second question/)
  })

  it('requires an Answer section', () => {
    expect(() => parseCardFile('## Q\nno answer', 'y.md')).toThrow(/missing a "### Answer"/)
  })

  it('derives the domain from the path when not given', () => {
    expect(parseCardFile('## Q\n### Answer\nA', 'system-design/caching_basics.md').domain).toBe(
      'System Design / Caching Basics',
    )
  })
})

describe('ids', () => {
  it('derives stable ids and dedupes', () => {
    const f = parseCardFile('## Same?\n### Answer\na\n## Same?\n### Answer\nb\n## X {#same}\n### Answer\nc', 'z.md')
    expect(assignIds([f]).ids[0]).toEqual(['same-2', 'same-3', 'same'])
  })

  it('rejects duplicate explicit ids', () => {
    const f = parseCardFile('## A {#dup}\n### Answer\na\n## B {#dup}\n### Answer\nb', 'z.md')
    expect(() => assignIds([f])).toThrow(/duplicate card id "dup"/)
  })
})

describe('buildContentFromSources', () => {
  it('merges file + card tags and renders HTML', () => {
    const { cards } = buildContentFromSources(TAGS, [{ file: 'x.md', source: FILE }], () => {})
    expect(cards[0].tags).toEqual(['topic-a', 'co'])
    expect(cards[0].difficulty).toBe('hard')
    expect(cards[0].answerHtml).toBe('<p>Answer one.</p>\n')
    expect(cards[1].id).toBe('second-question')
    expect(cards[0].hash).toMatch(/^[0-9a-f]{8}$/)
  })

  it('rejects unknown tags', () => {
    expect(() =>
      buildContentFromSources(TAGS, [{ file: 'x.md', source: '## Q\n<!-- tags: nope -->\n### Answer\nA' }], () => {}),
    ).toThrow(/unknown tag "nope"/)
  })

  it('validates tag parents', () => {
    expect(() => parseTags('a: { parent: missing }')).toThrow(/unknown parent/)
    expect(() => parseTags('a: { parent: b }\nb: { parent: a }')).toThrow(/cycle/)
  })
})

describe('parseSchedulerConfig', () => {
  it('defaults when empty and matches the committed scheduler.yml', () => {
    expect(parseSchedulerConfig('')).toEqual(DEFAULT_SCHEDULER)
    expect(parseSchedulerConfig(fs.readFileSync(SCHEDULER_FILE, 'utf8'))).toEqual(DEFAULT_SCHEDULER)
  })

  it('merges partial overrides', () => {
    const cfg = parseSchedulerConfig('quality: { hard: 2 }\nfirstIntervals: [1, 4]')
    expect(cfg.quality).toEqual({ again: 1, hard: 2, good: 4, easy: 5 })
    expect(cfg.firstIntervals).toEqual([1, 4])
  })

  it('rejects invalid values and unknown keys', () => {
    expect(() => parseSchedulerConfig('quality: { easy: 7 }')).toThrow(/quality.easy/)
    expect(() => parseSchedulerConfig('firstIntervals: [1]')).toThrow(/firstIntervals/)
    expect(() => parseSchedulerConfig('minEase: 3')).toThrow(/minEase/)
    expect(() => parseSchedulerConfig('startEaze: 2')).toThrow(/unknown setting "startEaze"/)
  })
})

describe('LaTeX', () => {
  const build = (source: string) => buildContentFromSources('', [{ file: 'm.md', source }], () => {}).cards[0]

  it('renders inline, display and fenced math, including in the question heading', () => {
    const card = build(
      '## What is $\\det(AB)$?\n\n### Answer\nInline $a^2$ and\n\n$$\n\\det(AB) = \\det A \\det B\n$$\n\n```math\nx^\\top y\n```\n',
    )
    expect(card.titleHtml).toContain('class="katex"')
    expect(card.answerHtml.match(/class="katex-display"/g)).toHaveLength(2)
    expect(card.answerHtml).toContain('<annotation encoding="application/x-tex">a^2</annotation>')
  })

  it('leaves dollar amounts and code alone', () => {
    const card = build('## Q\n### Answer\nIt costs $5 and $10.\n\n```sh\necho $HOME $PATH\n```\n')
    expect(card.answerHtml).not.toContain('katex')
  })

  it('fails the build on invalid LaTeX with the card location', () => {
    expect(() => build('\n## Q\n### Answer\n$\\frac{1}{$\n')).toThrow(/m\.md:2: invalid LaTeX/)
  })
})
