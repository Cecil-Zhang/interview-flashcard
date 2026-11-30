import { useEffect } from 'react'
import type { Card, CardState, Grade, SchedulerConfig, Tag } from '../lib/types'
import { GRADE_LABELS, formatDuration, previewIntervals } from '../lib/scheduler'
import { TagChip } from './TagChip'

interface Props {
  card: Card
  state: CardState | undefined
  tags: Record<string, Tag>
  scheduler: SchedulerConfig
  revealed: boolean
  now: number
  onReveal: () => void
  onGrade: (g: Grade) => void
}

const GRADES: Grade[] = [1, 2, 3, 4]

export function Flashcard({ card, state, tags, scheduler, revealed, now, onReveal, onGrade }: Props) {
  const preview = previewIntervals(state, now, scheduler)
  const updated = state?.lastHash && state.lastHash !== card.hash

  // Keyboard: Space/Enter reveals, 1-4 grades.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (!revealed && (e.key === ' ' || e.key === 'Enter')) {
        e.preventDefault()
        onReveal()
      } else if (revealed && ['1', '2', '3', '4'].includes(e.key)) {
        onGrade(Number(e.key) as Grade)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [revealed, onReveal, onGrade])

  return (
    <article className="card">
      <header className="card-meta">
        <span className="domain">{card.domain}</span>
        {card.difficulty && <span className={`difficulty d-${card.difficulty}`}>{card.difficulty}</span>}
        {!state && <span className="badge badge-new">new</span>}
        {updated && <span className="badge badge-updated" title="Edited since your last review">updated</span>}
      </header>

      <h2 className="question" dangerouslySetInnerHTML={{ __html: card.titleHtml }} />
      {card.tags.length > 0 && (
        <div className="chips">
          {card.tags.map((t) => (
            <TagChip key={t} tagKey={t} tag={tags[t]} />
          ))}
        </div>
      )}
      {card.questionHtml && <div className="md" dangerouslySetInnerHTML={{ __html: card.questionHtml }} />}

      {revealed ? (
        <>
          <hr />
          <div className="md answer" dangerouslySetInnerHTML={{ __html: card.answerHtml }} />
        </>
      ) : null}

      <footer className="card-actions">
        {revealed ? (
          <div className="grades">
            {GRADES.map((g) => (
              <button key={g} type="button" className={`grade g-${g}`} onClick={() => onGrade(g)}>
                <span>{GRADE_LABELS[g]}</span>
                <small>{preview[g]}</small>
              </button>
            ))}
          </div>
        ) : (
          <button type="button" className="primary reveal" onClick={onReveal}>
            Reveal answer
          </button>
        )}
        {state && (
          <p className="hint">
            Reviewed {state.reviewCount}× · last {formatDuration(now - state.lastReview)} ago
          </p>
        )}
      </footer>
    </article>
  )
}
