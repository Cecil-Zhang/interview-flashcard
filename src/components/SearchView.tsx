import { useDeferredValue, useEffect, useMemo, useRef, useState } from 'react'
import type { Card, CardState, CardStatus, Tag } from '../lib/types'
import type { SearchDoc, Segment } from '../lib/search'
import { search } from '../lib/search'
import { formatDuration } from '../lib/scheduler'
import { statusLabel } from '../lib/status'
import { MoreButton } from './CardActions'
import { TagChip } from './TagChip'
import { DIFFICULTY_COLORS } from './FilterSheet'
import { ChevronLeftIcon, ChevronRightIcon, SearchIcon, XIcon } from './Icons'

interface Props {
  index: SearchDoc[]
  tags: Record<string, Tag>
  states: Map<string, CardState>
  statuses: Map<string, CardStatus>
  now: number
  query: string
  onQueryChange: (q: string) => void
  selectedId: string | null
  onSelect: (id: string | null) => void
  /** Open the snooze/suspend sheet for a card. */
  onActions: (id: string) => void
}

export function SearchView({ index, tags, states, statuses, now, query, onQueryChange, selectedId, onSelect, onActions }: Props) {
  const deferred = useDeferredValue(query)
  const results = useMemo(() => search(index, deferred), [index, deferred])
  const selected = selectedId ? index.find((d) => d.card.id === selectedId)?.card : undefined
  const input = useRef<HTMLInputElement>(null)
  const scrollY = useRef(0)

  // Focus the field when the results list is shown, except on touch devices where it would pop the keyboard.
  useEffect(() => {
    if (!selected && window.matchMedia('(hover: hover)').matches) input.current?.focus()
  }, [selected])

  if (selected) {
    return (
      <CardDetail
        card={selected}
        state={states.get(selected.id)}
        status={statuses.get(selected.id)}
        tags={tags}
        now={now}
        onActions={() => onActions(selected.id)}
        onBack={() => {
          onSelect(null)
          requestAnimationFrame(() => window.scrollTo({ top: scrollY.current }))
        }}
      />
    )
  }

  const open = (id: string) => {
    scrollY.current = window.scrollY
    onSelect(id)
    window.scrollTo({ top: 0 })
  }

  return (
    <>
      <form className="searchbar" role="search" onSubmit={(e) => {
        e.preventDefault()
        if (results[0]) open(results[0].card.id)
      }}>
        <SearchIcon className="searchbar-icon" />
        <input
          ref={input}
          type="search"
          inputMode="search"
          enterKeyHint="search"
          placeholder="Questions, answers, tags"
          aria-label="Search cards"
          autoComplete="off"
          autoCorrect="off"
          spellCheck={false}
          value={query}
          onChange={(e) => onQueryChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') onQueryChange('')
          }}
        />
        {query && (
          <button type="button" className="searchbar-clear" aria-label="Clear search" onClick={() => {
            onQueryChange('')
            input.current?.focus()
          }}>
            <XIcon />
          </button>
        )}
      </form>

      {!deferred.trim() ? (
        <p className="search-hint">
          Search all {index.length} cards by words in the question or answer, a tag, a domain or a card id. Every word
          must match. Filters from Study don't apply here.
        </p>
      ) : (
        <section className="group">
          <h3 className="section-header">
            {results.length === 0 ? 'No results' : `${results.length}${results.length === 100 ? '+' : ''} result${results.length === 1 ? '' : 's'}`}
          </h3>
          {results.length > 0 && (
            <div className="list">
              {results.map(({ card, snippet }) => (
                <button key={card.id} type="button" className="row row-result" onClick={() => open(card.id)}>
                  <div className="row-result-main">
                    <span className="row-result-title" dangerouslySetInnerHTML={{ __html: card.titleHtml }} />
                    {snippet.length > 0 && (
                      <span className="row-result-snippet">
                        <Highlighted segments={snippet} />
                      </span>
                    )}
                    <span className="row-subtitle">
                      {statuses.has(card.id) && <span className="status-tag">{statusLabel(statuses.get(card.id)!)}</span>}
                      {card.domain}
                      {card.tags.length > 0 && ` · ${card.tags.map((t) => tags[t]?.label ?? t).join(', ')}`}
                    </span>
                  </div>
                  <ChevronRightIcon className="row-chevron" />
                </button>
              ))}
            </div>
          )}
        </section>
      )}
    </>
  )
}

function Highlighted({ segments }: { segments: Segment[] }) {
  return (
    <>
      {segments.map((s, i) => (s.hit ? <mark key={i}>{s.text}</mark> : <span key={i}>{s.text}</span>))}
    </>
  )
}

/** Read-only card view: browsing a card from search doesn't touch its schedule. */
function CardDetail({ card, state, status, tags, now, onBack, onActions }: {
  card: Card
  state: CardState | undefined
  status: CardStatus | undefined
  tags: Record<string, Tag>
  now: number
  onBack: () => void
  onActions: () => void
}) {
  const [revealed, setRevealed] = useState(false)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey || e.altKey) return
      if (document.querySelector('.sheet')) return
      if (e.key === 'Escape') onBack()
      else if (!revealed && (e.key === ' ' || e.key === 'Enter')) {
        e.preventDefault()
        setRevealed(true)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [revealed, onBack])

  const schedule = !state
    ? 'New · not studied yet'
    : `Reviewed ${state.reviewCount}× · ${state.due <= now ? 'due now' : `due in ${formatDuration(state.due - now)}`}`

  return (
    <>
      <button type="button" className="back-button" onClick={onBack}>
        <ChevronLeftIcon />
        Results
      </button>

      <article className="card">
        <div className="eyebrow eyebrow-actions">
          <span>{card.domain}</span>
          {card.difficulty && (
            <span className="difficulty" style={{ '--dot': DIFFICULTY_COLORS[card.difficulty] } as React.CSSProperties}>
              <span className="dot" />
              {card.difficulty}
            </span>
          )}
          {status && <span className="badge badge-gray">{statusLabel(status)}</span>}
          <MoreButton onClick={onActions} />
        </div>
        <h2 className="question" dangerouslySetInnerHTML={{ __html: card.titleHtml }} />
        {card.questionHtml && <div className="md question-body" dangerouslySetInnerHTML={{ __html: card.questionHtml }} />}
        {card.tags.length > 0 && (
          <div className="pills">
            {card.tags.map((t) => (
              <TagChip key={t} tagKey={t} tag={tags[t]} />
            ))}
          </div>
        )}
        {revealed && (
          <section className="answer">
            <div className="answer-label">Answer</div>
            <div className="md" dangerouslySetInnerHTML={{ __html: card.answerHtml }} />
          </section>
        )}
      </article>

      <p className="footnote">
        {schedule} · <code>#{card.id}</code> · {card.file}
      </p>

      {!revealed && (
        <div className="actionbar">
          <button type="button" className="btn btn-filled btn-large" onClick={() => setRevealed(true)}>
            Show Answer
            <kbd>Space</kbd>
          </button>
        </div>
      )}
    </>
  )
}
