import type { CardStatus } from '../lib/types'
import { SNOOZE_OPTIONS, snoozeUntil, statusLabel } from '../lib/status'
import { Sheet } from './Sheet'
import { MoreIcon } from './Icons'

/** "⋯" button that opens the card actions sheet. */
export function MoreButton({ onClick }: { onClick: () => void }) {
  return (
    <button type="button" className="more-button" onClick={onClick} aria-label="Card actions" title="Snooze or suspend">
      <MoreIcon />
    </button>
  )
}

interface Props {
  open: boolean
  status: CardStatus | undefined
  now: number
  onClose: () => void
  /** New status; undefined = back in study. */
  onChange: (status: CardStatus | undefined) => void
}

/** Snooze ("not learned yet") or suspend ("not useful") a card, or restore it. */
export function CardActions({ open, status, now, onClose, onChange }: Props) {
  const pick = (s: CardStatus | undefined) => {
    onChange(s)
    onClose()
  }

  return (
    <Sheet open={open} title={status ? statusLabel(status) : 'Hide Card'} onClose={onClose}>
      {status && (
        <section className="group">
          <div className="list">
            <button type="button" className="row row-button" onClick={() => pick(undefined)}>
              Restore to Study
            </button>
          </div>
          <p className="section-footer">
            {status.kind === 'suspended'
              ? 'Suspended cards never come up in Study.'
              : 'Snoozed cards come back on their own when the snooze ends.'}{' '}
            Restoring puts the card back in the queue with its schedule unchanged.
          </p>
        </section>
      )}

      <section className="group">
        <h3 className="section-header">Not yet · haven't learned it</h3>
        <div className="list">
          {SNOOZE_OPTIONS.map((o) => (
            <button
              key={o.label}
              type="button"
              className="row row-button"
              onClick={() => pick({ kind: 'snoozed', since: now, until: snoozeUntil(now, o.days) })}
            >
              {status?.kind === 'snoozed' ? `Snooze ${o.label.toLowerCase()}` : o.label}
            </button>
          ))}
        </div>
        <p className="section-footer">
          Hides the card without grading it, so its schedule isn't hurt. A card you've never reviewed comes back as
          new.
        </p>
      </section>

      {status?.kind !== 'suspended' && (
        <section className="group">
          <h3 className="section-header">Not useful for interviews</h3>
          <div className="list">
            <button type="button" className="row row-button is-destructive" onClick={() => pick({ kind: 'suspended', since: now })}>
              Suspend Card
            </button>
          </div>
          <p className="section-footer">
            Hidden from Study until you restore it. Find suspended cards under Settings → Hidden Cards, and delete
            them from the markdown when you're sure.
          </p>
        </section>
      )}
    </Sheet>
  )
}
