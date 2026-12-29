import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { Box, Download, ScanLine, Square } from 'lucide-react'
import { Region, retake, type Target } from './Region'
import { compact, request, sessionPath } from './scans'

const ModelPreview = lazy(() => import('./ModelPreview'))

type Job = {
  state: 'idle' | 'running' | 'ready' | 'error'
  key: string
  message: string
  percent: number
  depth?: number[]
  outlines?: number[]
  omitted?: number[]
  triangles?: number
  generation: number
  target?: Target
  weak: number
  weakAreaPercent?: number
  faceGuided?: boolean
  orbitElevation?: [number, number]
  estimatedBase?: boolean
  fallback?: 'silhouette'
  fallbackReason?: string
  updated?: number
}

export function useReconstruction(id: string, key: string, active: boolean) {
  const path = sessionPath(id) + '/reconstruction'
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const sequence = useRef(0)

  useEffect(() => {
    if (!active) return
    const current = ++sequence.current
    let timer = 0
    async function poll() {
      let delay = 5000
      try {
        const response = await request(path)
        const info: Job = await response.json()
        if (sequence.current !== current) return
        setError('')
        setJob(info)
        if (info.state === 'error') return
        if (info.state === 'ready') delay = 1600
        if (info.state === 'running') delay = 1300
      } catch (e) {
        if (sequence.current === current) setError((e as Error).message)
      }
      if (sequence.current === current) timer = window.setTimeout(poll, delay)
    }
    void poll()
    return () => { sequence.current++; window.clearTimeout(timer) }
  }, [active, path, key, refresh])

  async function command(method: 'POST' | 'DELETE') {
    sequence.current++
    setSending(true)
    setError('')
    try {
      const response = await request(path, { method })
      setJob(await response.json())
      return true
    } catch (e) {
      setError((e as Error).message)
      return false
    } finally {
      setSending(false)
      setRefresh(n => n + 1)
    }
  }

  const current = job?.key === key ? job : undefined
  return { job: current, path, error, sending, command, refresh: () => setRefresh(n => n + 1) }
}

type Props = {
  task: ReturnType<typeof useReconstruction>
  count: number
  length: string
  onLength: (value: string) => void
  waiting: boolean
}

export function MultiView({ task, count, length, onLength, waiting }: Props) {
  const { job, path, error, sending, command } = task
  const running = job?.state === 'running'
  const ready = job?.state === 'ready' && !waiting
  const valid = Number(length) > 0 && Number(length) <= 5000
  const query = ready ? '?key=' + job.key + '&generation=' + job.generation : ''
  const url = ready && valid ? path + '/stl' + query + '&length_mm=' + Number(length) : ''
  const [mesh, setMesh] = useState<{ url: string; data: ArrayBuffer; scores: Uint8Array }>()
  const [visible, setVisible] = useState(true)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const target = job?.target
  async function change(action: () => Promise<unknown>) {
    if (busy || target?.busy) return
    setBusy(true)
    setNotice('')
    try {
      await action()
      task.refresh()
    } catch (e) { setNotice((e as Error).message) }
    finally { setBusy(false) }
  }
  const [failure, setFailure] = useState('')
  const [retry, setRetry] = useState(0)
  const approximate = ready && job.fallback === 'silhouette'
  const autoStarted = useRef('')
  const [attempt, setAttempt] = useState(0)
  const commandRef = useRef(command)
  useEffect(() => { commandRef.current = command })
  const jobKey = job?.key
  const idle = job?.state === 'idle'
  useEffect(() => { setAttempt(0) }, [jobKey])
  useEffect(() => {
    if (count < 4 || waiting || !idle || !jobKey || autoStarted.current === jobKey || attempt >= 5) return
    // Wait for a pause between photos, so a running scan is not cancelled by every new capture.
    const timer = window.setTimeout(async () => {
      autoStarted.current = jobKey
      if (await commandRef.current('POST')) return
      // The previous job may still be releasing the GPU.
      autoStarted.current = ''
      setAttempt(n => n + 1)
    }, 8000)
    return () => window.clearTimeout(timer)
  }, [count, waiting, idle, jobKey, attempt])
  useEffect(() => {
    setFailure('')
    if (!url) return
    let live = true
    const timer = window.setTimeout(async () => {
      try {
        const [data, scores] = await Promise.all([url, path + '/quality' + query].map(async p =>
          (await request(p, {}, 60000)).arrayBuffer()))
        if (live) setMesh({ url, data, scores: new Uint8Array(scores) })
      } catch (e) {
        if (live) setFailure((e as Error).message)
      }
    }, 200)
    return () => { live = false; window.clearTimeout(timer) }
  }, [url, retry, path, query])

  const message = waiting ? 'Fotoğraflar alınıyor…' : count < 4 ? 'Ayrıntılı model için en az 4 fotoğraf gerekli.'
    : !job && !error ? 'Tarama kontrol ediliyor…' : error || job?.message || 'Fotoğraflar hazır.'
  return <>
    {ready && (job.weakAreaPercent ?? 0) > 50 && <p className="scan-note" role="status">
      {job.fallback === 'silhouette' ? <><strong>Yaklaşık AI modeli.</strong> Yalnızca nesnenin dış sınırlarından üretildi, yüzey ayrıntısı içermez. Nedeni: {job.fallbackReason ?? 'Ortak yüzey bulunamadı.'}</> : <><strong>Derinlik yetersiz.</strong> Yüzeyin %{job.weakAreaPercent?.toLocaleString('tr-TR', { maximumFractionDigits: 2 })}’inde ölçüm güveni düşük.
      {job.orbitElevation && <> Çekimler {job.orbitElevation.join('–')}° yukarıdan yapılmış.
        {job.estimatedBase && ' Taban tahmini.'} Nesne hizasından bir tur daha çek ve tepeden birkaç kare ekle.</>}</>}
    </p>}
    {approximate && <button className="start-stereo" disabled={sending} onClick={() => command('POST')}>
      <Box size={17}/>{sending ? 'Başlatılıyor…' : 'Ayrıntılı modeli yeniden dene'}
    </button>}
    <p className="scan-note">{approximate ? 'Modeli döndürüp inceleyebilir veya STL olarak indirebilirsin.' : ready
      ? (visible ? 'Kırmızı alanlarda derinlik ölçümü zayıf.' : 'Zayıf bölgeler gizli.') + ' Yeniden taramak için modelde bir noktaya dokun. Sarı halka seçimini gösterir.'
      : 'Objenin etrafında küçük adımlarla ilerle. Her yüzeyi üst üste binen açılardan göster. Çekim bitince tüm fotoğrafları birlikte işle.'}</p>
    <div className="model-stage">
      {ready ? <>
        {mesh && valid && <Suspense fallback={<div className="model-message">Önizleme açılıyor…</div>}>
          <ModelPreview data={mesh.data} scores={mesh.scores} visible={visible && !approximate} target={target}
            onPick={face => !approximate && mesh.url === url && change(() => request(path + '/target' + query + '&face=' + face, { method: 'POST' }))}/>
        </Suspense>}
        {mesh?.url !== url && <div className="model-message" role="status">
          {!valid ? 'Uzunluk 0 ile 5000 mm arasında olmalı.' : failure || 'Model yükleniyor…'}
          {failure && <button className="filter" onClick={() => setRetry(n => n + 1)}>Tekrar dene</button>}
        </div>}
      </> : <div className="model-message" role="status">
        <ScanLine size={28}/><b>{message}</b>
        {running ? <>
          <progress value={job.percent} max="100" aria-label="Model oluşturma ilerlemesi"/>
          <button className="filter" disabled={sending} onClick={() => command('DELETE')}><Square size={13}/> Durdur</button>
        </> : count >= 4 && !waiting && <>
          <button className="start-stereo" disabled={sending} onClick={() => command('POST')}>
            <Box size={17}/>{sending ? 'Başlatılıyor…' : count + ' fotoğrafı işle'}
          </button>
          <span>İlk hesaplama birkaç dakika sürebilir. İşlem sunucuda devam eder.</span>
        </>}
      </div>}
    </div>
    {ready && <>
      {!approximate && <div className="region-bar">
        <label><input type="checkbox" checked={visible} onChange={e => setVisible(e.target.checked)}/> Zayıf bölgeleri göster</label>
        {!target && job.weak > 0 && <button className="filter" disabled={busy} onClick={() => {
          setVisible(true)
          void change(() => request(path + '/target' + query, { method: 'POST' }))
        }}>Tekrar çekilecek bölge öner</button>}
        {!!job.generation && <span>+{job.generation} bölge çekimi · Son çekimde {job.updated} nokta doğrulandı</span>}
      </div>}
      {target && <>
        <Region path={path} target={target}/>
        <div className="region-bar">
          <span>Bağlı telefondan çek veya</span>
          <label className="filter">Fotoğraf seç<input hidden type="file" accept="image/jpeg,image/png,image/webp"
            disabled={busy || target.busy} onChange={e => {
              const file = e.target.files?.[0]
              e.target.value = ''
              if (file) void change(async () => retake(path, target, await compact(file)))
            }}/></label>
          <button className="filter" disabled={busy || target.busy}
            onClick={() => change(() => request(path + '/target/' + target.token, { method: 'DELETE' }))}>Seçimi bitir</button>
        </div>
      </>}
      {(busy || notice) && <p className="scan-note" role="status">{busy ? 'İşleniyor…' : notice}</p>}
      <div className="depth-report" role="status">
        <b>{(job.depth?.length ?? 0) + (job.outlines?.length ?? 0)}/{count} kare kullanıldı</b>
        <span>{job.depth?.length} derinlik</span>
        <span>{job.outlines?.length} yalnızca sınır</span>
        {job.faceGuided && <span>Yapay zekâ destekli yüz hizalama</span>}
        <span>{job.triangles?.toLocaleString('tr-TR')} üçgen</span>
        {job.weakAreaPercent != null && <span title="Kırmızı üçgenlerin toplam yüzey alanındaki payı">
          Düşük güvenli alan %{job.weakAreaPercent.toLocaleString('tr-TR', { maximumFractionDigits: 2 })}
        </span>}
      </div>
      {!!job.omitted?.length && <p className="scan-note">Eşleşmeyen kareler ({job.omitted.join(', ')}). Sınırları düzelt veya ara açılardan tekrar çek.</p>}
      <div className="model-actions">
        <label>Model uzunluğu
          <input type="number" min={.1} max={5000} step="any" value={length} onChange={e => onLength(e.target.value)}/>mm
        </label>
        {url && <a className="primary" href={url} download><Download size={16}/>STL indir</a>}
      </div>
      <p className="scan-note">Ölçek için nesnenin gerçek uzunluğunu gir. Derinliği ölçülemeyen yerlerde şekil, komşu yüzeyler ve dış sınırlarla tamamlanır.</p>
    </>}
  </>
}
