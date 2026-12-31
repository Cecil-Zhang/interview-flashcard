import { useRef, useState } from 'react'
import type { Card, CardStatus } from '../lib/types'
import type { History, Settings } from '../lib/storage'
import { parseHistory, serializeHistory } from '../lib/storage'
import type { SyncStatus } from '../lib/useSync'
import { syncText } from './SyncIndicator'
import { MinusIcon, PlusIcon } from './Icons'
import { statusLabel } from '../lib/status'

interface Props {
  settings: Settings
  history: History
  /** Snoozed and suspended cards, most recently hidden first. */
  hidden: Array<{ card: Card; status: CardStatus }>
  onRestore: (id: string) => void
  syncStatus: SyncStatus
  onUpdate: (patch: Partial<Settings>) => void
  onSyncNow: () => void
  onImport: (history: History) => void
  onReset: () => void
}

const TOKEN_URL = 'https://github.com/settings/tokens/new?scopes=gist&description=interview-flashcard'

export function SettingsView({ settings, history, hidden, onRestore, syncStatus, onUpdate, onSyncNow, onImport, onReset }: Props) {
  const { log } = history
  const [token, setToken] = useState('')
  const [message, setMessage] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)

  const exportHistory = () => {
    const blob = new Blob([serializeHistory(history)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `flashcard-history-${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const importHistory = async (file: File) => {
    try {
      const imported = parseHistory(await file.text())
      onImport(imported)
      const n = imported.log.length
      setMessage(`Imported ${n} review${n === 1 ? '' : 's'}${imported.status.length ? ` and ${imported.status.length} snooze/suspend changes` : ''}.`)
    } catch (e) {
      setMessage(`Import failed: ${e instanceof Error ? e.message : String(e)}`)
    }
  }

  const setNewPerDay = (n: number) => onUpdate({ newPerDay: Math.min(500, Math.max(0, n)) })

  return (
    <>
      <section className="group">
        <h3 className="section-header">Sync</h3>
        {settings.gistToken ? (
          <>
            <div className="list">
              <div className="row">
                <span className="row-title">Status</span>
                <span className={`row-value${syncStatus.kind === 'error' ? ' is-error' : ''}`}>{syncText(syncStatus)}</span>
              </div>
              {settings.gistId && (
                <div className="row">
                  <span className="row-title">Gist</span>
                  <code className="row-value">{settings.gistId.slice(0, 8)}…</code>
                </div>
              )}
              <button type="button" className="row row-button" onClick={onSyncNow} disabled={syncStatus.kind === 'syncing'}>
                Sync Now
              </button>
              <button
                type="button"
                className="row row-button is-destructive"
                onClick={() => onUpdate({ gistToken: undefined, gistId: undefined })}
              >
                Disconnect This Device
              </button>
            </div>
            <p className="section-footer">Review history is kept in a secret GitHub Gist and merged across your devices.</p>
          </>
        ) : (
          <>
            <form
              className="list"
              onSubmit={(e) => {
                e.preventDefault()
                if (token.trim()) onUpdate({ gistToken: token.trim(), gistId: undefined })
                setToken('')
              }}
            >
              <div className="row row-input">
                <input
                  type="password"
                  placeholder="GitHub token (ghp_…)"
                  autoComplete="off"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  aria-label="GitHub token"
                />
                <button type="submit" className="btn btn-filled btn-small" disabled={!token.trim()}>
                  Connect
                </button>
              </div>
            </form>
            <p className="section-footer">
              History is saved in this browser only. To share it between devices,{' '}
              <a href={TOKEN_URL} target="_blank" rel="noreferrer">
                create a GitHub token
              </a>{' '}
              with only the <code>gist</code> scope and paste it here on each device. It's stored only in this browser.
            </p>
          </>
        )}
      </section>

      <section className="group">
        <h3 className="section-header">Study</h3>
        <div className="list">
          <div className="row">
            <span className="row-title">New cards per day</span>
            <div className="stepper">
              <span className="stepper-value">{settings.newPerDay}</span>
              <div className="stepper-buttons">
                <button type="button" aria-label="Fewer" onClick={() => setNewPerDay(settings.newPerDay - 5)}>
                  <MinusIcon />
                </button>
                <button type="button" aria-label="More" onClick={() => setNewPerDay(settings.newPerDay + 5)}>
                  <PlusIcon />
                </button>
              </div>
            </div>
          </div>
          <div className="row">
            <span className="row-title">Due order</span>
            <div className="segmented segmented-small" role="group" aria-label="Due card order">
              <button
                type="button"
                className={settings.dueOrder === 'priority' ? 'is-active' : ''}
                onClick={() => onUpdate({ dueOrder: 'priority' })}
              >
                Priority
              </button>
              <button
                type="button"
                className={settings.dueOrder === 'oldest' ? 'is-active' : ''}
                onClick={() => onUpdate({ dueOrder: 'oldest' })}
              >
                Oldest first
              </button>
            </div>
          </div>
        </div>
        <p className="section-footer">
          {settings.dueOrder === 'oldest'
            ? 'Due cards come in the order they became due, earliest first.'
            : 'Cards most overdue relative to their interval come first, boosted by tag weight (e.g. Must know).'}
        </p>
      </section>

      <HiddenCards title="Snoozed" items={hidden.filter((h) => h.status.kind === 'snoozed')} onRestore={onRestore} />
      <HiddenCards title="Suspended" items={hidden.filter((h) => h.status.kind === 'suspended')} onRestore={onRestore} />
      {hidden.length === 0 && (
        <section className="group">
          <h3 className="section-header">Hidden Cards</h3>
          <div className="list">
            <div className="row row-empty">No snoozed or suspended cards</div>
          </div>
          <p className="section-footer">
            Use the ⋯ button on a card to snooze it (not learned yet) or suspend it (not useful). Hidden cards don't
            come up in Study but can still be found in Search.
          </p>
        </section>
      )}

      <section className="group">
        <h3 className="section-header">Backup</h3>
        <div className="list">
          <button type="button" className="row row-button" onClick={exportHistory}>
            Export History
          </button>
          <button type="button" className="row row-button" onClick={() => fileInput.current?.click()}>
            Import History
          </button>
        </div>
        <input
          ref={fileInput}
          type="file"
          accept="application/json,.json"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) void importHistory(f)
            e.target.value = ''
          }}
        />
        {message && <p className="section-footer">{message}</p>}
      </section>

      <section className="group">
        <div className="list">
          <button
            type="button"
            className="row row-button is-destructive"
            onClick={() => {
              if (confirm('Delete all review history and snoozed/suspended cards stored in this browser? (Synced history in the Gist is not touched.)'))
                onReset()
            }}
          >
            Clear Local History
          </button>
        </div>
        <p className="section-footer">
          {log.length} review{log.length === 1 ? '' : 's'} stored on this device.
        </p>
      </section>
    </>
  )
}

function HiddenCards({ title, items, onRestore }: {
  title: string
  items: Array<{ card: Card; status: CardStatus }>
  onRestore: (id: string) => void
}) {
  if (!items.length) return null
  return (
    <section className="group">
      <h3 className="section-header">
        {title} · {items.length}
      </h3>
      <div className="list">
        {items.map(({ card, status }) => (
          <div className="row" key={card.id}>
            <div className="row-stacked hidden-card">
              <span className="row-title" dangerouslySetInnerHTML={{ __html: card.titleHtml }} />
              <span className="row-subtitle">
                {status.kind === 'snoozed' ? `${statusLabel(status)} · ` : ''}
                {card.domain}
              </span>
            </div>
            <button type="button" className="btn btn-tinted btn-small" onClick={() => onRestore(card.id)}>
              Restore
            </button>
          </div>
        ))}
      </div>
    </section>
  )
}
