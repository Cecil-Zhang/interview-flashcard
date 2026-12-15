/** Minimal stroke icons (24×24, currentColor). */
import type { SVGProps } from 'react'

type P = SVGProps<SVGSVGElement>
const base = (props: P) => ({
  width: 24,
  height: 24,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.9,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
  ...props,
})

export const CardsIcon = (p: P) => (
  <svg {...base(p)}>
    <rect x="3" y="7.5" width="14" height="13" rx="2.8" />
    <path d="M7 4.5h11a3 3 0 0 1 3 3v9" />
  </svg>
)

export const ChartIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="M5 20v-6M12 20V5M19 20v-9" strokeWidth={3} />
  </svg>
)

// Gear: ring + 8 teeth.
const teeth = Array.from({ length: 8 }, (_, i) => {
  const a = (i * Math.PI) / 4
  const p = (r: number) => `${(12 + r * Math.cos(a)).toFixed(2)} ${(12 + r * Math.sin(a)).toFixed(2)}`
  return `M${p(7.2)}L${p(9.6)}`
}).join('')
export const GearIcon = (p: P) => (
  <svg {...base(p)}>
    <circle cx="12" cy="12" r="6.2" />
    <circle cx="12" cy="12" r="2.4" />
    <path d={teeth} strokeWidth={2.6} />
  </svg>
)

export const FilterIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="M4 7h16M7 12h10M10 17h4" />
  </svg>
)

const cloud = 'M7.2 18.5h10a4.2 4.2 0 0 0 .5-8.37A6 6 0 0 0 6.1 9.4a4.6 4.6 0 0 0 1.1 9.1z'
export const CloudCheckIcon = (p: P) => (
  <svg {...base(p)}>
    <path d={cloud} />
    <path d="M9.4 13.6l1.9 1.9 3.5-3.8" />
  </svg>
)
export const CloudOffIcon = (p: P) => (
  <svg {...base(p)}>
    <path d={cloud} />
    <path d="M4 4l16 16" />
  </svg>
)
export const CloudAlertIcon = (p: P) => (
  <svg {...base(p)}>
    <path d={cloud} />
    <path d="M12 10.5v3M12 16h.01" />
  </svg>
)
export const SyncIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="M19.5 12a7.5 7.5 0 0 1-13 5.1M4.5 12a7.5 7.5 0 0 1 13-5.1" />
    <path d="M17.8 3.5v3.6h-3.6M6.2 20.5v-3.6h3.6" />
  </svg>
)

export const CheckIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="M5 12.5l4.5 4.5L19 7.5" />
  </svg>
)

export const CheckCircleIcon = (p: P) => (
  <svg {...base(p)}>
    <circle cx="12" cy="12" r="9.5" />
    <path d="M7.8 12.3l3 3 5.4-6" />
  </svg>
)

export const XIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="M6 6l12 12M18 6L6 18" />
  </svg>
)

export const MinusIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="M6 12h12" />
  </svg>
)
export const PlusIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="M12 6v12M6 12h12" />
  </svg>
)

export const SearchIcon = (p: P) => (
  <svg {...base(p)}>
    <circle cx="10.5" cy="10.5" r="6.5" />
    <path d="m15.5 15.5 5 5" />
  </svg>
)

export const ChevronLeftIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="m15 5-7 7 7 7" />
  </svg>
)

export const ChevronRightIcon = (p: P) => (
  <svg {...base(p)}>
    <path d="m9 5 7 7-7 7" />
  </svg>
)

export const MoreIcon = (p: P) => (
  <svg {...base(p)} fill="currentColor" stroke="none">
    <circle cx="5.5" cy="12" r="1.9" />
    <circle cx="12" cy="12" r="1.9" />
    <circle cx="18.5" cy="12" r="1.9" />
  </svg>
)
