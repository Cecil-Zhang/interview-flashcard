import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import content from 'virtual:content'
import type { Card, CardStatus, Grade, ReviewEntry, StatusEntry } from './lib/types'
import { computeStates, formatDuration } from './lib/scheduler'
import type { StudyMode } from './lib/picker'
import { buildQueue, filterCards, firstSeenToday, pickNext, pickPractice } from './lib/picker'
import type { History, Settings } from './lib/storage'
import { loadLog, loadSettings, loadStatus, mergeLogs, saveLog, saveSettings, saveStatus } from './lib/storage'
import { computeStatuses, statusEntry, statusLabel } from './lib/status'
import { useSync } from './lib/useSync'
import { Flashcard } from './components/Flashcard'
import { FilterSheet, countActive } from './components/FilterSheet'
import { StatsView } from './components/StatsView'
import { SettingsView } from './components/SettingsView'
import { SyncIndicator } from './components/SyncIndicator'
import { SearchView } from './components/SearchView'
import { CardActions } from './components/CardActions'
import type { ToastData } from './components/Toast'
import { Toast } from './components/Toast'
import { buildIndex } from './lib/search'
import type { SearchDoc } from './lib/search'
import { CardsIcon, ChartIcon, CheckCircleIcon, FilterIcon, GearIcon, SearchIcon } from './components/Icons'

type View = 'study' | 'search' | 'stats' | 'settings'

const VIEWS: Array<{ id: View; title: string; Icon: typeof CardsIcon }> = [
  { id: 'study', title: 'Study', Icon: CardsIcon },
  { id: 'search', title: 'Search', Icon: SearchIcon },
  { id: 'stats', title: 'Stats', Icon: ChartIcon },
  { id: 'settings', title: 'Settings', Icon: GearIcon },
]

export default function App() {
  const { cards, tags, scheduler } = content
  const [view, setView] = useState<View>('study')
  const [log, setLogState] = useState<ReviewEntry[]>(loadLog)
  const [settings, setSettings] = useState<Settings>(loadSettings)
  const [now, setNow] = useState(Date.now)
  const [currentId, setCurrentId] = useState<string | null>(null)
  const [revealed, setRevealed] = useState(false)
  const [practice, setPractice] = useState(false)
  const [filtersOpen, setFiltersOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [searchSelected, setSearchSelected] = useState<string | null>(null)
  const [statusLog, setStatusLogState] = useState<StatusEntry[]>(loadStatus)
  /** Card whose snooze/suspend sheet is open. */
  const [actionsFor, setActionsFor] = useState<string | null>(null)
  const [toast, setToast] = useState<ToastData | null>(null)

  const setLog = useCallback((fn: (cur: ReviewEntry[]) => ReviewEntry[]) => {
    setLogState((cur) => {
      const next = fn(cur)
      if (next !== cur) saveLog(next)
      return next
    })
  }, [])

  const setStatusLog = useCallback((fn: (cur: StatusEntry[]) => StatusEntry[]) => {
    setStatusLogState((cur) => {
      const next = fn(cur)
      if (next !== cur) saveStatus(next)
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

  const history = useMemo<History>(() => ({ log, status: statusLog }), [log, statusLog])
  const onMerged = useCallback(
    (merged: History) => {
      setLog((cur) => mergeLogs(cur, merged.log))
      setStatusLog((cur) => mergeLogs(cur, merged.status))
    },
    [setLog, setStatusLog],
  )
  const { status, syncNow, scheduleSync } = useSync(history, onMerged, settings, updateSettings)

  // Tick so "Again" cards (due in 10 min) come back without a reload.
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 30_000)
    return () => window.clearInterval(id)
  }, [])

  // Built on first visit to Search (HTML → text for every card), then cached. Content is static per build.
  const searchIndex = useRef<SearchDoc[] | null>(null)
  if (view === 'search') searchIndex.current ??= buildIndex(cards, tags)

  const states = useMemo(() => computeStates(log, scheduler), [log, scheduler])
  const statuses = useMemo(() => computeStatuses(statusLog, now), [statusLog, now])
  const filtered = useMemo(() => filterCards(cards, settings.filters, tags), [cards, settings.filters, tags])
  // Snoozed and suspended cards never come up in Study (due, new or practice).
  const studyCards = useMemo(() => filtered.filter((c) => !statuses.has(c.id)), [filtered, statuses])
  const queue = useMemo(
    () => buildQueue(studyCards, states, tags, log, settings.newPerDay, now, settings.dueOrder),
    [studyCards, states, tags, log, settings.newPerDay, now, settings.dueOrder],
  )

  const mode = settings.studyMode
  // Practice ("nothing left, drill the weakest") only applies to the mixed mode.
  const practicing = practice && mode === 'mixed'

  // The card just answered, so the re-pick doesn't show it twice in a row.
  const avoidId = useRef<string | undefined>(undefined)

  // Keep the current card while it is still in scope; otherwise pick the next one.
  const current = useMemo(() => {
    const keep = currentId ? studyCards.find((c) => c.id === currentId) : undefined
    if (keep) return keep
    return (
      pickNext(queue, avoidId.current, mode) ?? (practicing ? pickPractice(studyCards, states, avoidId.current) : null)
    )
  }, [currentId, studyCards, queue, mode, practicing, states])

  /** Switch between due-only, new-only and mixed. Drops the current card if it isn't in the new pool. */
  const setMode = useCallback(
    (m: StudyMode) => {
      if (m === mode) return
      updateSettings({ studyMode: m })
      avoidId.current = undefined
      setCurrentId(null)
      setRevealed(false)
    },
    [mode, updateSettings],
  )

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

  /** Snooze, suspend or restore a card (from Study, Search or Settings), with Undo. */
  const setCardStatus = useCallback(
    (id: string, next: CardStatus | undefined) => {
      const prev = statuses.get(id)
      const t = Date.now()
      setStatusLog((cur) => [...cur, statusEntry(id, t, next)])
      scheduleSync()
      setNow(t)
      if (next && id === currentId) {
        avoidId.current = id
        setCurrentId(null)
        setRevealed(false)
      }
      setToast({
        id: t,
        text: next ? (next.kind === 'suspended' ? 'Card suspended' : statusLabel(next)) : 'Restored to Study',
        onUndo: () => {
          setStatusLog((cur) => [...cur, statusEntry(id, Math.max(Date.now(), t + 1), prev)])
          scheduleSync()
          setNow(Date.now())
        },
      })
    },
    [statuses, currentId, setStatusLog, scheduleSync],
  )
  const dismissToast = useCallback(() => setToast(null), [])
  const closeActions = useCallback(() => setActionsFor(null), [])

  const hidden = useMemo(
    (): Array<{ card: Card; status: CardStatus }> =>
      (cards as Card[])
        .filter((c) => statuses.has(c.id))
        .map((card) => ({ card, status: statuses.get(card.id)! }))
        .sort((a, b) => b.status.since - a.status.since),
    [cards, statuses],
  )
  const hiddenInScope = filtered.length - studyCards.length

  const nextDue = useMemo(() => {
    let min = Infinity
    for (const c of studyCards) {
      const s = states.get(c.id)
      if (s && s.due > now) min = Math.min(min, s.due)
    }
    return min
  }, [studyCards, states, now])
  // In "new" mode: when the next repeat of a card first learned today comes back.
  const nextLearning = useMemo(() => {
    const seen = firstSeenToday(log, now)
    let min = Infinity
    for (const c of studyCards) {
      const s = states.get(c.id)
      // Only same-session repeats (Again/Hard), not the card's next regular review.
      if (s && seen.has(c.id) && s.drill && s.due > now && s.due < s.scheduledDue) min = Math.min(min, s.due)
    }
    return min
  }, [studyCards, states, log, now])
  const unseenCount = useMemo(() => studyCards.filter((c) => !states.has(c.id)).length, [studyCards, states])

  const activeFilters = countActive(settings.filters)
  const go = useCallback((v: View) => {
    // Tapping Search again while a card is open goes back to the results.
    if (v === 'search') setSearchSelected((sel) => (view === 'search' ? null : sel))
    setView(v)
    window.scrollTo({ top: 0 })
  }, [view])

  // "/" jumps to Search from anywhere (unless typing in a field).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey) return
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      if (document.querySelector('.sheet')) return
      e.preventDefault()
      setSearchSelected(null)
      setView('search')
      requestAnimationFrame(() => document.querySelector<HTMLInputElement>('.searchbar input')?.focus())
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  const closeFilters = useCallback(() => setFiltersOpen(false), [])

  return (
    <div className={`app view-${view}`}>
      <header className="navbar">
        <div className="navbar-inner">
          <div className="brand">
            <img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" width={22} height={22} />
            Flashcards
          </div>
          <nav className="segmented" aria-label="Sections">
            {VIEWS.map(({ id, title }) => (
              <button key={id} type="button" className={view === id ? 'is-active' : ''} onClick={() => go(id)}>
                {title}
              </button>
            ))}
          </nav>
          <div className="navbar-trailing" />
        </div>
      </header>

      <main className="content">
        <div className="page-head">
          <h1 className="large-title">{VIEWS.find((v) => v.id === view)!.title}</h1>
          <div className="page-actions">
            {view === 'study' && (
              <button
                type="button"
                className={`icon-button${activeFilters ? ' is-tinted' : ''}`}
                onClick={() => setFiltersOpen(true)}
                aria-label={`Filters${activeFilters ? ` (${activeFilters} active)` : ''}`}
                title="Filters"
              >
                <FilterIcon />
                {activeFilters > 0 && <span className="icon-badge">{activeFilters}</span>}
              </button>
            )}
            <SyncIndicator status={status} onClick={() => go('settings')} />
          </div>
        </div>

        {view === 'study' && (
          <>
            <div className="counters">
              <div className="segmented study-mode" role="group" aria-label="Study mode">
                <button type="button" className={mode === 'mixed' ? 'is-active' : ''} onClick={() => setMode('mixed')}>
                  All
                </button>
                <button type="button" className={mode === 'due' ? 'is-active' : ''} onClick={() => setMode('due')}>
                  Due <strong className="count-green">{queue.due.length}</strong>
                </button>
                <button type="button" className={mode === 'new' ? 'is-active' : ''} onClick={() => setMode('new')}>
                  New <strong className="count-blue">{queue.fresh.length}</strong>
                </button>
              </div>
              <button type="button" className="counter counter-plain" onClick={() => setFiltersOpen(true)}>
                {activeFilters ? `${filtered.length} of ${cards.length} cards` : `${cards.length} cards`}
              </button>
              {hiddenInScope > 0 && (
                <button type="button" className="counter counter-plain" onClick={() => go('settings')}>
                  <strong>{hiddenInScope}</strong> hidden
                </button>
              )}
            </div>

            {current ? (
              <>
                {practicing && !queue.due.length && !queue.fresh.length && (
                  <p className="banner">Practice mode · nothing is due, so you're drilling your weakest cards.</p>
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
                  onActions={() => setActionsFor(current.id)}
                />
              </>
            ) : (
              <div className="empty">
                {cards.length === 0 ? (
                  <>
                    <h2>No cards yet</h2>
                    <p>
                      Add markdown files under <code>content/cards/</code>.
                    </p>
                  </>
                ) : filtered.length === 0 ? (
                  <>
                    <h2>No matching cards</h2>
                    <p>Try removing some filters.</p>
                    <button type="button" className="btn btn-tinted" onClick={() => setFiltersOpen(true)}>
                      Edit Filters
                    </button>
                  </>
                ) : studyCards.length === 0 ? (
                  <>
                    <h2>All matching cards are hidden</h2>
                    <p>Every card that matches your filters is snoozed or suspended.</p>
                    <button type="button" className="btn btn-tinted" onClick={() => go('settings')}>
                      Manage Hidden Cards
                    </button>
                  </>
                ) : mode === 'due' ? (
                  <>
                    <CheckCircleIcon className="empty-icon" />
                    <h2>No reviews due</h2>
                    {Number.isFinite(nextDue) && <p>Next review is due in {formatDuration(nextDue - now)}.</p>}
                    {queue.fresh.length > 0 && (
                      <button type="button" className="btn btn-tinted" onClick={() => setMode('new')}>
                        Learn {queue.fresh.length} New Cards
                      </button>
                    )}
                  </>
                ) : mode === 'new' ? (
                  <>
                    <CheckCircleIcon className="empty-icon" />
                    <h2>{unseenCount > 0 ? 'Daily new-card limit reached' : 'No new cards left'}</h2>
                    <p>
                      {unseenCount > 0
                        ? `${unseenCount} unseen cards remain. Raise "New cards per day" in Settings to keep going.`
                        : 'You have seen every card that matches your filters.'}
                      {Number.isFinite(nextLearning) && ` A card you're learning comes back in ${formatDuration(nextLearning - now)}.`}
                    </p>
                    {queue.due.length > 0 && (
                      <button type="button" className="btn btn-tinted" onClick={() => setMode('due')}>
                        Review {queue.due.length} Due Cards
                      </button>
                    )}
                  </>
                ) : (
                  <>
                    <CheckCircleIcon className="empty-icon" />
                    <h2>All caught up</h2>
                    {Number.isFinite(nextDue) && <p>Next card is due in {formatDuration(nextDue - now)}.</p>}
                    <button type="button" className="btn btn-tinted" onClick={() => setPractice(true)}>
                      Practice Anyway
                    </button>
                  </>
                )}
              </div>
            )}
          </>
        )}
        {view === 'search' && (
          <SearchView
            index={searchIndex.current ?? []}
            tags={tags}
            states={states}
            statuses={statuses}
            now={now}
            query={searchQuery}
            onQueryChange={setSearchQuery}
            selectedId={searchSelected}
            onSelect={setSearchSelected}
            onActions={setActionsFor}
          />
        )}
        {view === 'stats' && <StatsView cards={cards} tags={tags} states={states} log={log} statuses={statuses} now={now} />}
        {view === 'settings' && (
          <SettingsView
            settings={settings}
            history={history}
            hidden={hidden}
            onRestore={(id) => setCardStatus(id, undefined)}
            syncStatus={status}
            onUpdate={updateSettings}
            onSyncNow={() => void syncNow()}
            onImport={(imported) => {
              onMerged(imported)
              scheduleSync()
            }}
            onReset={() => {
              setLog(() => [])
              setStatusLog(() => [])
            }}
          />
        )}
      </main>

      <nav className="tabbar" aria-label="Sections">
        {VIEWS.map(({ id, title, Icon }) => (
          <button key={id} type="button" className={view === id ? 'is-active' : ''} onClick={() => go(id)}>
            <Icon />
            <span>{title}</span>
          </button>
        ))}
      </nav>

      <CardActions
        open={actionsFor !== null}
        status={actionsFor ? statuses.get(actionsFor) : undefined}
        now={now}
        onClose={closeActions}
        onChange={(next) => actionsFor && setCardStatus(actionsFor, next)}
      />
      <Toast toast={toast} onDismiss={dismissToast} />

      <FilterSheet
        open={filtersOpen}
        onClose={closeFilters}
        cards={cards}
        tags={tags}
        filters={settings.filters}
        matching={filtered.length}
        onChange={(filters) => {
          updateSettings({ filters })
          setCurrentId(null)
        }}
      />
    </div>
  )
}
