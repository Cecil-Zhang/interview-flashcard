import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import content from 'virtual:content'
import type { Grade, ReviewEntry } from './lib/types'
import { computeStates, formatDuration } from './lib/scheduler'
import { buildQueue, filterCards, pickNext, pickPractice } from './lib/picker'
import type { Settings } from './lib/storage'
import { loadLog, loadSettings, mergeLogs, saveLog, saveSettings } from './lib/storage'
import { useSync } from './lib/useSync'
import { Flashcard } from './components/Flashcard'
import { FilterSheet, countActive } from './components/FilterSheet'
import { StatsView } from './components/StatsView'
import { SettingsView } from './components/SettingsView'
import { SyncIndicator } from './components/SyncIndicator'
import { SearchView } from './components/SearchView'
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

  // Built on first visit to Search (HTML → text for every card), then cached. Content is static per build.
  const searchIndex = useRef<SearchDoc[] | null>(null)
  if (view === 'search') searchIndex.current ??= buildIndex(cards, tags)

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
              <span className="counter counter-green">
                <strong>{queue.due.length}</strong> due
              </span>
              <span className="counter counter-blue">
                <strong>{queue.fresh.length}</strong> new
              </span>
              <button type="button" className="counter counter-plain" onClick={() => setFiltersOpen(true)}>
                {activeFilters ? `${filtered.length} of ${cards.length} cards` : `${cards.length} cards`}
              </button>
            </div>

            {current ? (
              <>
                {practice && !queue.due.length && !queue.fresh.length && (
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
            now={now}
            query={searchQuery}
            onQueryChange={setSearchQuery}
            selectedId={searchSelected}
            onSelect={setSearchSelected}
          />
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

      <nav className="tabbar" aria-label="Sections">
        {VIEWS.map(({ id, title, Icon }) => (
          <button key={id} type="button" className={view === id ? 'is-active' : ''} onClick={() => go(id)}>
            <Icon />
            <span>{title}</span>
          </button>
        ))}
      </nav>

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
