import type { View } from './scans'

export type Choice = { numbers: number[]; rotations: number[] }

// Prefer camera direction when known. For file uploads estimate a useful
// starting orientation from the silhouette in the original image proportions.
function describe(view: View) {
  const points = view.outline!
  const xs = points.map(p => p[0]), ys = points.map(p => p[1])
  const width = Math.max(...xs) - Math.min(...xs)
  const height = Math.max(...ys) - Math.min(...ys)
  const area = Math.abs(points.reduce((sum, [x, y], i) => {
    const [u, v] = points[(i + 1) % points.length]
    return sum + x * v - y * u
  }, 0)) / 2
  const aspect = (width * view.size[0]) / (height * view.size[1])
  const fill = area / (width * height)
  const sector = view.sector === null ? -1 : Number(view.sector)
  const heading = Math.floor(sector / 3)
  return { number: view.number, aspect, fill, area, heading, level: sector % 3 }
}

type Candidate = ReturnType<typeof describe>

export function chooseViews(views: View[], fixed: Choice | null): Choice {
  const candidates = views.filter(v => v.state === 'ok' && v.outline?.length).map(describe)
    .filter(v => Number.isFinite(v.aspect) && v.aspect > 0 && v.area > 0)
  const numbers = [0, 1, 2].map(i => candidates.find(v => v.number === fixed?.numbers[i])?.number ?? 0)
  const rotations = numbers.map((n, i) => n && fixed ? fixed.rotations[i] : 0)
  function pick(i: number, score: (v: Candidate) => number) {
    if (numbers[i]) return candidates.find(v => v.number === numbers[i])
    let winner: Candidate | undefined
    let best = -Infinity
    for (const v of candidates) {
      if (numbers.includes(v.number)) continue
      const value = score(v)
      if (value > best) {
        best = value
        winner = v
      }
    }
    if (winner) numbers[i] = winner.number
    return winner
  }

  const top = pick(0, v => (v.level === 2 ? 4 : 0) + (v.aspect <= 1 ? 1 : 0)
    + Math.min(v.area, .35) * 3 + v.fill - .25 * Math.abs(Math.log(v.aspect)))
  if (top && !fixed?.numbers[0] && top.aspect > 1.15) rotations[0] = 1
  const side = pick(1, v => (v.level === 1 && v.heading % 4 === 2 ? 4 : 0)
    + Math.log(Math.min(4, v.aspect)) + v.fill + Math.min(v.area, .2))
  if (top && side && (!fixed || fixed.numbers[2])) {
    // The front width/height should agree with the other two projections.
    const ratio = (v: Candidate, i: number) => rotations[i] % 2 ? 1 / v.aspect : v.aspect
    const expected = ratio(top, 0) * ratio(side, 1)
    pick(2, v => {
      const frontal = v.level === 1 && v.heading % 4 === 0
      const mismatch = Math.abs(Math.log(v.aspect / expected))
      if (!frontal && (mismatch > .42 || (v.level === 2 && top.level === 2))) return -Infinity
      return (frontal ? 4 : 0) + (v.heading === 0 ? .5 : 0) + v.fill - mismatch
    })
  }
  return { numbers, rotations }
}
