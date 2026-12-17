import { memo } from 'react'

const limbs = [[11, 13, 15], [12, 14, 16], [23, 25, 27], [24, 26, 28]]
const torso = [11, 12, 24, 23, 11]

function bones(points, indices) {
  return indices.map(i => points[i]).filter(Boolean).map(p => p.join(',')).join(' ')
}

// Authored points are normalized to the source frame, not to the dancer.
// Fit the body to each thumbnail, preserving the source aspect ratio.
export const Pose = memo(function Pose({ move, aspect = 16 / 9 }) {
  const points = {}
  for (const [id, [x, y]] of Object.entries(move?.pose?.norm_xy || {})) {
    points[id] = [x * aspect, y]
  }
  if (!points[11] || !points[12] || !points[23] || !points[24]) return null
  const middle = (a, b) => points[a].map((n, i) => (n + points[b][i]) / 2)
  const [sx, sy] = middle(11, 12)
  const [hx, hy] = middle(23, 24)
  const unit = Math.max(0.01, Math.hypot(sx - hx, sy - hy))
  const head = [sx + (sx - hx) * 0.25, sy - unit * 0.4]
  // Older authored charts stop at the knees. Extend their stance for readability.
  for (const knee of [25, 26]) {
    const foot = knee + 2
    if (!points[foot] && points[knee] && !move?.pose?.norm_xy?.['27'] && !move?.pose?.norm_xy?.['28']) {
      const [x, y] = points[knee]
      points[foot] = [x + (x - hx) * .42, y + unit * .8]
    }
  }
  // Frame the hips and torso consistently so a waving arm doesn't zoom or
  // recenter the whole dancer. Leave room for extended hands and kicks.
  const [cx, cy, size] = move.frame || [hx, hy, unit]
  const scale = Math.max(unit * .9, size)
  const view = [cx - scale * 2.55, cy - scale * 2.8, scale * 5.1, scale * 5.05]
  return <svg className="pose" aria-hidden="true" viewBox={view.join(' ')}
    stroke="currentColor" fill="currentColor" strokeLinecap="round" strokeLinejoin="round">
    <circle cx={head[0]} cy={head[1]} r={unit * .245} stroke="none" />
    <polygon points={bones(points, torso)} strokeWidth={unit * .12} />
    {limbs.map(([a, b, c], i) => <g key={a} strokeWidth={unit * (i < 2 ? .245 : .32)}>
      <polyline points={bones(points, [a, b])} fill="none" />
      <polyline points={bones(points, [b, c])} fill="none" stroke={i < 2 ? 'var(--hands)' : 'currentColor'} />
    </g>)}
  </svg>
})

export function Skeleton({ landmarks }) {
  if (!landmarks) return null
  const pts = landmarks.map(p => p.v > 0.4 ? [p.x * 100, p.y * 100] : null)
  return <svg className="skeleton" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
    {[torso, ...limbs].map((ids, i) => <polyline key={i} points={bones(pts, ids)} />)}
    {limbs.flat().map(i => pts[i] && <circle key={i} cx={pts[i][0]} cy={pts[i][1]} r="0.95" />)}
  </svg>
}
