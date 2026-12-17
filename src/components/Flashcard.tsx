import { useEffect } from 'react'
import type { Card, CardState, Grade, SchedulerConfig, Tag } from '../lib/types'
import { GRADE_LABELS, formatDuration, previewIntervals } from '../lib/scheduler'
import { TagChip } from './TagChip'
import { DIFFICULTY_COLORS } from './FilterSheet'
import { MoreButton } from './CardActions'

interface Props {
  card: Card
  state: CardState | undefined
  tags: Record<string, Tag>
  scheduler: SchedulerConfig
  revealed: boolean
  now: number
  onReveal: () => void
  onGrade: (g: Grade) => void
  /** Open the snooze/suspend sheet. */
  onActions: () => void
}

const GRADES: Grade[] = [1, 2, 3, 4]

export function Flashcard({ card, state, tags, scheduler, revealed, now, onReveal, onGrade, onActions }: Props) {
  const preview = previewIntervals(state, now, scheduler)
  const updated = state?.lastHash && state.lastHash !== card.hash

  // Keyboard: Space/Enter reveals, 1-4 grades.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (document.querySelector('.sheet')) return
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
    <>
      <article className="card">
        <div className="eyebrow eyebrow-actions">
          <span>{card.domain}</span>
          {card.difficulty && (
            <span className="difficulty" style={{ '--dot': DIFFICULTY_COLORS[card.difficulty] } as React.CSSProperties}>
              <span className="dot" />
              {card.difficulty}
            </span>
          )}
          {!state && <span className="badge badge-blue">New</span>}
          {updated && (
            <span className="badge badge-orange" title="Edited since your last review">
              Updated
            </span>
          )}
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

      {state && (
        <p className="footnote">
          Reviewed {state.reviewCount}× · last {formatDuration(now - state.lastReview)} ago
        </p>
      )}

      <div className="actionbar">
        {revealed ? (
          <div className="grades">
            {GRADES.map((g) => (
              <button key={g} type="button" className={`grade grade-${g}`} onClick={() => onGrade(g)}>
                <span className="grade-label">{GRADE_LABELS[g]}</span>
                <span className="grade-sub">{preview[g]}</span>
                <kbd>{g}</kbd>
              </button>
            ))}
          </div>
        ) : (
          <button type="button" className="btn btn-filled btn-large" onClick={onReveal}>
            Show Answer
            <kbd>Space</kbd>
          </button>
        )}
      </div>
    </>
  )
}
