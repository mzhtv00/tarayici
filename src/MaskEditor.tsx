import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { Check, Eraser, Hand, Paintbrush, Redo2, RotateCcw, Undo2, X, ZoomIn, ZoomOut } from 'lucide-react'
import { request, sessionPath, type View } from './scans'

type Point = [number, number]
type Stroke = { erase: boolean; width: number; points: Point[] }
type Props = {
  id: string
  view: View
  roles: string[]
  index: number
  onClose: () => void
  onSave: (view: View, index: number) => void
}

function paint(ctx: CanvasRenderingContext2D, stroke: Stroke, from = 0) {
  ctx.globalCompositeOperation = stroke.erase ? 'destination-out' : 'source-over'
  ctx.strokeStyle = ctx.fillStyle = '#6eff3e'
  ctx.lineCap = ctx.lineJoin = 'round'
  ctx.lineWidth = stroke.width
  ctx.beginPath()
  const [x, y] = stroke.points[from]
  if (stroke.points.length === 1) {
    ctx.arc(x, y, stroke.width / 2, 0, Math.PI * 2)
    ctx.fill()
  } else {
    ctx.moveTo(x, y)
    for (let i = from + 1; i < stroke.points.length; i++) ctx.lineTo(...stroke.points[i])
    ctx.stroke()
  }
}

function redraw(canvas: HTMLCanvasElement, view: View, strokes: Stroke[], count: number) {
  const ctx = canvas.getContext('2d')!
  const { width, height } = canvas
  ctx.clearRect(0, 0, width, height)
  ctx.globalCompositeOperation = 'source-over'
  if (view.outline) {
    ctx.beginPath()
    for (const loop of [view.outline, ...view.holes ?? []]) {
      loop.forEach(([x, y], i) => {
        if (!i) ctx.moveTo(x * width, y * height)
        else ctx.lineTo(x * width, y * height)
      })
      ctx.closePath()
    }
    ctx.fillStyle = '#6eff3e'
    ctx.fill('evenodd')
  }
  for (let i = 0; i < count; i++) paint(ctx, strokes[i])
}

export function MaskEditor({ id, view, roles, index, onClose, onSave }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const cursor = useRef<HTMLDivElement>(null)
  const strokes = useRef<Stroke[]>([])
  const current = useRef<Stroke | null>(null)
  const pan = useRef<Point | null>(null)
  const [count, setCount] = useState(0)
  const [target, setTarget] = useState(index)
  const [tool, setTool] = useState<'add' | 'erase' | 'pan'>(view.outline ? 'erase' : 'add')
  const [brush, setBrush] = useState(4)
  const [zoom, setZoom] = useState(1)
  const [busy, setBusy] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const [error, setError] = useState('')
  const [width, height] = view.size
  const path = sessionPath(id) + '/views/' + view.number

  useEffect(() => {
    const modal = dialog.current!
    modal.showModal()
    redraw(canvas.current!, view, [], 0)
    return () => modal.close()
  }, [view])

  function historyTo(n: number) {
    if (current.current || busy || n < 0 || n > strokes.current.length) return
    setError('')
    setCount(n)
    redraw(canvas.current!, view, strokes.current, n)
  }

  function point(e: PointerEvent<HTMLCanvasElement>): Point {
    const rect = e.currentTarget.getBoundingClientRect()
    const x = (e.clientX - rect.left) / rect.width
    const y = (e.clientY - rect.top) / rect.height
    Object.assign(cursor.current!.style, { left: x * 100 + '%', top: y * 100 + '%', visibility: 'visible' })
    return [x * width, y * height]
  }

  function start(e: PointerEvent<HTMLCanvasElement>) {
    if (!loaded || busy || !e.isPrimary || e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    if (tool === 'pan') {
      pan.current = [viewport.current!.scrollLeft + e.clientX, viewport.current!.scrollTop + e.clientY]
      return
    }
    setError('')
    current.current = { erase: tool === 'erase', width: brush * width / 100, points: [point(e)] }
    paint(e.currentTarget.getContext('2d')!, current.current)
  }

  function move(e: PointerEvent<HTMLCanvasElement>) {
    if (!e.isPrimary) return
    if (pan.current) {
      viewport.current!.scrollTo(pan.current[0] - e.clientX, pan.current[1] - e.clientY)
      return
    }
    const p = point(e)
    if (!current.current) return
    const stroke = current.current
    stroke.points.push(p)
    paint(e.currentTarget.getContext('2d')!, stroke, stroke.points.length - 2)
  }

  function finish(e: PointerEvent<HTMLCanvasElement>) {
    if (!e.isPrimary) return
    pan.current = null
    if (!current.current) return
    strokes.current.splice(count, strokes.current.length, current.current)
    current.current = null
    setCount(count + 1)
  }

  function resize(next: number) {
    const box = viewport.current!
    const x = (box.scrollLeft + box.clientWidth / 2) / box.scrollWidth
    const y = (box.scrollTop + box.clientHeight / 2) / box.scrollHeight
    setZoom(next)
    if (next === 1 && tool === 'pan') setTool('add')
    requestAnimationFrame(() => box.scrollTo(x * box.scrollWidth - box.clientWidth / 2, y * box.scrollHeight - box.clientHeight / 2))
  }

  async function save(reset = false) {
    setBusy(true)
    setError('')
    try {
      let body: FormData | undefined
      if (!reset) {
        const png = await new Promise<Blob | null>(resolve => canvas.current!.toBlob(resolve, 'image/png'))
        if (!png) throw new Error('Düzeltme hazırlanamadı.')
        body = new FormData()
        body.append('mask', png, 'mask.png')
      }
      const result = await request(path + '/mask?revision=' + (view.revision ?? 0), { method: reset ? 'DELETE' : 'PUT', body })
      onSave(await result.json(), reset ? index : target)
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }

  return <dialog ref={dialog} className="mask-editor" aria-labelledby="edit-title"
    onCancel={e => { e.preventDefault(); if (!busy) onClose() }}
    onKeyDown={e => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        historyTo(count + (e.shiftKey ? 1 : -1))
      }
    }}>
    <div className="edit-header">
      <h2 id="edit-title">Sınırı düzelt <span>#{view.number}</span></h2>
      {!!roles.length && <select aria-label="Modeldeki görünüş" value={target} disabled={busy} onChange={e => setTarget(+e.target.value)}>
        {roles.map((name, i) => <option value={i} key={name}>{name}</option>)}
      </select>}
      <button disabled={busy} aria-label="Kapat" onClick={onClose}><X size={20}/></button>
    </div>
    <p className="scan-note">Yeşil alan modelde kalır. Taşan kenarları sil, eksikleri boya. İçeriden silmek delik açabilir.</p>
    <div className="edit-bar">
      <button aria-pressed={tool === 'add'} onClick={() => setTool('add')}><Paintbrush size={16}/>Ekle</button>
      <button aria-pressed={tool === 'erase'} onClick={() => setTool('erase')}><Eraser size={16}/>Sil</button>
      <label>Fırça<input type="range" min=".5" max="20" step=".5" value={brush} onChange={e => setBrush(+e.target.value)}/></label>
      <button aria-label="Geri al" title="Geri al" disabled={!count || busy} onClick={() => historyTo(count - 1)}><Undo2 size={17}/></button>
      <button aria-label="Yinele" title="Yinele" disabled={count === strokes.current.length || busy} onClick={() => historyTo(count + 1)}><Redo2 size={17}/></button>
    </div>
    <div className="edit-viewport" ref={viewport}>
      <div className="edit-photo" style={{ aspectRatio: width / height, width: 'min(' + zoom * 100 + '%, ' + zoom * 100 * width / height + 'cqh)' }}>
        <img src={path + '/image?full=true'} alt={'Kare ' + view.number} draggable={false} onLoad={() => setLoaded(true)}
          onError={() => setError('Fotoğraf yüklenemedi. Düzenleyiciyi yeniden aç.')}/>
        <canvas ref={canvas} width={width} height={height} style={{ cursor: tool === 'pan' ? 'grab' : 'crosshair' }}
          onPointerDown={start} onPointerMove={move} onLostPointerCapture={finish}
          onPointerLeave={() => { cursor.current!.style.visibility = 'hidden' }}/>
        <div ref={cursor} className="brush-tip" hidden={tool === 'pan'} style={{ width: brush + '%', background: tool === 'erase' ? '#ff765c77' : '#92ff4866' }}/>
      </div>
    </div>
    <div className="edit-bar zoom-bar">
      <button aria-label="Uzaklaştır" disabled={zoom === 1} onClick={() => resize(zoom - 1)}><ZoomOut size={17}/></button>
      <span>{zoom}×</span>
      <button aria-label="Yakınlaştır" disabled={zoom === 5} onClick={() => resize(zoom + 1)}><ZoomIn size={17}/></button>
      <button aria-pressed={tool === 'pan'} disabled={zoom === 1} onClick={() => setTool('pan')}><Hand size={16}/>Kaydır</button>
      {view.corrected && <button className="restore" disabled={busy} onClick={() => save(true)}><RotateCcw size={15}/>İlk sınıra dön</button>}
    </div>
    {error && <div role="alert" className="error-banner">{error}</div>}
    <div className="edit-footer">
      <button disabled={busy} onClick={onClose}>İptal</button>
      <button className="primary" disabled={busy || !loaded || !count} onClick={() => save()}><Check size={17}/>{busy ? 'Kaydediliyor…' : 'Modele uygula'}</button>
    </div>
  </dialog>
}
