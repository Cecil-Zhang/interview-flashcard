import { useRef, useState } from 'react'
import type { ReviewEntry } from '../lib/types'
import type { Settings } from '../lib/storage'
import { parseHistory, serializeHistory } from '../lib/storage'
import type { SyncStatus } from '../lib/useSync'

interface Props {
  settings: Settings
  log: ReviewEntry[]
  syncStatus: SyncStatus
  onUpdate: (patch: Partial<Settings>) => void
  onSyncNow: () => void
  onImport: (entries: ReviewEntry[]) => void
  onReset: () => void
}

const TOKEN_URL = 'https://github.com/settings/tokens/new?scopes=gist&description=interview-flashcard'

export function SettingsView({ settings, log, syncStatus, onUpdate, onSyncNow, onImport, onReset }: Props) {
  const [token, setToken] = useState('')
  const [message, setMessage] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)

  const exportHistory = () => {
    const blob = new Blob([serializeHistory(log)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `flashcard-history-${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const importHistory = async (file: File) => {
    try {
      const entries = parseHistory(await file.text())
      onImport(entries)
      setMessage(`Imported ${entries.length} review(s).`)
    } catch (e) {
      setMessage(`Import failed: ${e instanceof Error ? e.message : String(e)}`)
    }
  }

  return (
    <section className="settings">
      <h3>Sync across devices</h3>
      {settings.gistToken ? (
        <>
          <p>
            Syncing to a secret Gist{settings.gistId ? <> (<code>{settings.gistId.slice(0, 8)}…</code>)</> : null}.{' '}
            <SyncLine status={syncStatus} />
          </p>
          <div className="row">
            <button type="button" onClick={onSyncNow} disabled={syncStatus.kind === 'syncing'}>
              Sync now
            </button>
            <button
              type="button"
              className="danger"
              onClick={() => onUpdate({ gistToken: undefined, gistId: undefined })}
            >
              Disconnect this device
            </button>
          </div>
        </>
      ) : (
        <>
          <p>
            Your history is saved in this browser only. To share it between phone and laptop,{' '}
            <a href={TOKEN_URL} target="_blank" rel="noreferrer">
              create a GitHub token
            </a>{' '}
            with <strong>only the <code>gist</code> scope</strong>, then paste it here on each device. It is stored only in
            this browser.
          </p>
          <form
            className="row"
            onSubmit={(e) => {
              e.preventDefault()
              if (token.trim()) onUpdate({ gistToken: token.trim(), gistId: undefined })
              setToken('')
            }}
          >
            <input
              type="password"
              placeholder="ghp_…"
              autoComplete="off"
              value={token}
              onChange={(e) => setToken(e.target.value)}
            />
            <button type="submit" className="primary">
              Connect
            </button>
          </form>
        </>
      )}

      <h3>Study</h3>
      <label className="row">
        New cards per day
        <input
          type="number"
          min={0}
          max={500}
          value={settings.newPerDay}
          onChange={(e) => onUpdate({ newPerDay: Math.max(0, Number(e.target.value) || 0) })}
        />
      </label>

      <h3>Backup</h3>
      <div className="row">
        <button type="button" onClick={exportHistory}>
          Export history
        </button>
        <button type="button" onClick={() => fileInput.current?.click()}>
          Import history
        </button>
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
      </div>
      {message && <p className="hint">{message}</p>}

      <h3>Danger zone</h3>
      <button
        type="button"
        className="danger"
        onClick={() => {
          if (confirm('Delete all review history stored in this browser? (Synced history in the Gist is not touched.)')) onReset()
        }}
      >
        Clear local history
      </button>
      <p className="hint">{log.length} review(s) stored locally.</p>
    </section>
  )
}

export function SyncLine({ status }: { status: SyncStatus }) {
  switch (status.kind) {
    case 'off':
      return <span className="hint">Not synced</span>
    case 'syncing':
      return <span className="hint">Syncing…</span>
    case 'ok':
      return <span className="hint">Synced {new Date(status.at).toLocaleTimeString()}</span>
    case 'error':
      return <span className="error">Sync failed: {status.message}</span>
  }
}
