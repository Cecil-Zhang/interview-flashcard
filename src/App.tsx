import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import content from 'virtual:content'
import type { Grade, ReviewEntry } from './lib/types'
import { computeStates, formatDuration } from './lib/scheduler'
import { buildQueue, filterCards, pickNext, pickPractice } from './lib/picker'
import type { Settings } from './lib/storage'
import { loadLog, loadSettings, mergeLogs, saveLog, saveSettings } from './lib/storage'
import { useSync } from './lib/useSync'
import { Flashcard } from './components/Flashcard'
import { FilterBar } from './components/FilterBar'
import { StatsView } from './components/StatsView'
import { SettingsView, SyncLine } from './components/SettingsView'

type View = 'study' | 'stats' | 'settings'

export default function App() {
  const { cards, tags, scheduler } = content
  const [view, setView] = useState<View>('study')
  const [log, setLogState] = useState<ReviewEntry[]>(loadLog)
  const [settings, setSettings] = useState<Settings>(loadSettings)
  const [now, setNow] = useState(Date.now)
  const [currentId, setCurrentId] = useState<string | null>(null)
  const [revealed, setRevealed] = useState(false)
  const [practice, setPractice] = useState(false)

  const setLog = useCallback((fn: (cur: ReviewEntry[]) => ReviewEntry[]) => {
    setLogState((cur) => {
      const next = fn(cur)
      if (next !== cur) saveLog(next)
      return next
    })
  }, [])

  const updateSettings = useCallback((patch: Partial<Settings>) => {
    setSettings((cur) => {
      const next = { ...cur, ...patch }
      saveSettings(next)
      return next
    })
  }, [])

  const { status, syncNow, scheduleSync } = useSync(log, setLog, settings, updateSettings)

  // Tick so "Again" cards (due in 10 min) come back without a reload.
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 30_000)
    return () => window.clearInterval(id)
  }, [])

  const states = useMemo(() => computeStates(log, scheduler), [log, scheduler])
  const filtered = useMemo(() => filterCards(cards, settings.filters, tags), [cards, settings.filters, tags])
  const queue = useMemo(
    () => buildQueue(filtered, states, tags, log, settings.newPerDay, now),
    [filtered, states, tags, log, settings.newPerDay, now],
  )

  // The card just answered, so the re-pick doesn't show it twice in a row.
  const avoidId = useRef<string | undefined>(undefined)

  // Keep the current card while it is still in scope; otherwise pick the next one.
  const current = useMemo(() => {
    const keep = currentId ? filtered.find((c) => c.id === currentId) : undefined
    if (keep) return keep
    return pickNext(queue, avoidId.current) ?? (practice ? pickPractice(filtered, states, avoidId.current) : null)
  }, [currentId, filtered, queue, practice, states])

  useEffect(() => {
    if ((current?.id ?? null) !== currentId) {
      setCurrentId(current?.id ?? null)
      setRevealed(false)
    }
  }, [current, currentId])

  const grade = useCallback(
    (g: Grade) => {
      if (!current) return
      const t = Date.now()
      setLog((cur) => [...cur, { c: current.id, t, g, h: current.hash }])
      scheduleSync()
      avoidId.current = current.id
      setNow(t)
      setCurrentId(null)
      setRevealed(false)
    },
    [current, setLog, scheduleSync],
  )

  const nextDue = useMemo(() => {
    let min = Infinity
    for (const c of filtered) {
      const s = states.get(c.id)
      if (s && s.due > now) min = Math.min(min, s.due)
    }
    return min
  }, [filtered, states, now])

  return (
    <div className="app">
      <header className="topbar">
        <h1>Flashcards</h1>
        <div className="counts" title="Due · New">
          <span className="count-due">{queue.due.length}</span>
          <span className="count-new">{queue.fresh.length}</span>
        </div>
        <nav>
          {(['study', 'stats', 'settings'] as View[]).map((v) => (
            <button key={v} type="button" className={view === v ? 'tab tab-active' : 'tab'} onClick={() => setView(v)}>
              {v[0].toUpperCase() + v.slice(1)}
            </button>
          ))}
        </nav>
      </header>

      <main>
        {view === 'study' && (
          <>
            <FilterBar
              cards={cards}
              tags={tags}
              filters={settings.filters}
              matching={filtered.length}
              onChange={(filters) => {
                updateSettings({ filters })
                setCurrentId(null)
              }}
            />
            {current ? (
              <>
                {practice && !queue.due.length && !queue.fresh.length && (
                  <p className="banner">Practice mode — nothing due, showing your weakest cards.</p>
                )}
                <Flashcard
                  key={current.id}
                  card={current}
                  state={states.get(current.id)}
                  tags={tags}
                  scheduler={scheduler}
                  revealed={revealed}
                  now={now}
                  onReveal={() => setRevealed(true)}
                  onGrade={grade}
                />
              </>
            ) : (
              <div className="empty">
                {cards.length === 0 ? (
                  <p>No cards yet. Add markdown files under <code>content/cards/</code>.</p>
                ) : filtered.length === 0 ? (
                  <p>No cards match the current filters.</p>
                ) : (
                  <>
                    <p className="big">All caught up 🎉</p>
                    {Number.isFinite(nextDue) && <p className="hint">Next card due in {formatDuration(nextDue - now)}.</p>}
                    <button type="button" className="primary" onClick={() => setPractice(true)}>
                      Practice anyway
                    </button>
                  </>
                )}
              </div>
            )}
          </>
        )}
        {view === 'stats' && <StatsView cards={cards} tags={tags} states={states} log={log} now={now} />}
        {view === 'settings' && (
          <SettingsView
            settings={settings}
            log={log}
            syncStatus={status}
            onUpdate={updateSettings}
            onSyncNow={() => void syncNow()}
            onImport={(entries) => {
              setLog((cur) => mergeLogs(cur, entries))
              scheduleSync()
            }}
            onReset={() => setLog(() => [])}
          />
        )}
      </main>

      <footer className="statusbar">
        <SyncLine status={status} />
      </footer>
    </div>
  )
}
