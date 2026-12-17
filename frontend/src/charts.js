import { useEffect, useState } from 'react'

export function useChart(name) {
  const [chart, setChart] = useState(null)
  useEffect(() => {
    if (!name) return
    const controller = new AbortController()
    fetch('/api/routine/' + encodeURIComponent(name), { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error('No continuous movement')
        return response.json()
      })
      .then(data => {
        const moves = frameDancer(data.moves, data.aspect_ratio)
        setChart({ name, moves, groups: data.groups, aspect: data.aspect_ratio })
      })
      .catch(error => {
        if (error.name !== 'AbortError') setChart({ name, moves: [], error: true })
      })
    return () => controller.abort()
  }, [name])
  return name && chart?.name === name ? chart : null
}

export function nextIndex(moves, ms) {
  let lo = 0
  let hi = moves.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (moves[mid].start_ms <= ms) lo = mid + 1
    else hi = mid
  }
  return lo
}

export function formatTime(time) {
  return Math.floor(time / 60) + ':' + String(Math.floor(time % 60)).padStart(2, '0')
}

// Follow the general position of the dancer, keeping short steps and dips
// visible within the frame. Compute this once when the chart loads.
function frameDancer(moves, aspect) {
  const anchors = moves.map(({ pose }) => {
    const p = pose.norm_xy
    if (!p[11] || !p[12] || !p[23] || !p[24]) return null
    const x = (p[23][0] + p[24][0]) * aspect / 2
    const y = (p[23][1] + p[24][1]) / 2
    const size = Math.hypot(x - (p[11][0] + p[12][0]) * aspect / 2, y - (p[11][1] + p[12][1]) / 2)
    return [x, y, size]
  })
  return moves.map((move, i) => {
    if (!anchors[i]) return move
    const center = [0, 0, 0]
    let total = 0
    const first = nextIndex(moves, move.start_ms - 800)
    for (let j = first; j < moves.length && moves[j].start_ms < move.start_ms + 800; j++) {
      if (!anchors[j]) continue
      const weight = 1 - Math.abs(move.start_ms - moves[j].start_ms) / 800
      for (let k = 0; k < 3; k++) center[k] += anchors[j][k] * weight
      total += weight
    }
    return { ...move, frame: center.map(v => v / total) }
  })
}

// Interpolate the full time between samples. Keep limbs at their measured
// lengths as they rotate, even on a large sweep between two camera frames.
const parents = { 13: 11, 14: 12, 15: 13, 16: 14, 25: 23, 26: 24, 27: 25, 28: 26 }
export function guideAt(poses, ms, aspect = 16 / 9) {
  const next = nextIndex(poses, ms)
  const a = poses[next - 1]
  const b = poses[next]
  if (!a) return b?.start_ms - ms < 500 ? b : null
  if (ms - a.start_ms > 650) return null
  if (!b || b.start_ms - a.start_ms > 650 || a.start_ms === ms) return a
  const t = (ms - a.start_ms) / (b.start_ms - a.start_ms)
  const from = a.pose.norm_xy
  const to = b.pose.norm_xy
  const points = {}
  // Numeric landmark keys iterate in anatomical order, from roots to tips.
  for (const key of Object.keys({ ...from, ...to })) {
    const start = from[key]
    const end = to[key]
    const parent = parents[key]
    if (!start || !end) {
      points[key] = start || end
    } else if (!parent || !from[parent] || !to[parent]) {
      points[key] = start.map((v, i) => v + (end[i] - v) * t)
    } else {
      const dx = (start[0] - from[parent][0]) * aspect
      const dy = start[1] - from[parent][1]
      const ex = (end[0] - to[parent][0]) * aspect
      const ey = end[1] - to[parent][1]
      const arc = Math.atan2(dx * ey - dy * ex, dx * ex + dy * ey)
      const angle = Math.atan2(dy, dx) + t * arc
      const length = (1 - t) * Math.hypot(dx, dy) + t * Math.hypot(ex, ey)
      points[key] = [points[parent][0] + Math.cos(angle) * length / aspect,
        points[parent][1] + Math.sin(angle) * length]
    }
  }
  const frame = a.frame && b.frame && a.frame.map((v, i) => v + (b.frame[i] - v) * t)
  return { pose: { norm_xy: points }, frame }
}
