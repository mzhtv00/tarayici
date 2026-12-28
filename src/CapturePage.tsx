import { useEffect, useRef, useState } from 'react'
import { Camera, Pause, Play, RotateCcw, ScanLine, Upload } from 'lucide-react'
import { capture, compact, jpeg, newer, request, sectorName, sessionPath, states, type Detection, type Session } from './scans'
import { Region, retake, type Target } from './Region'
import { Outline } from './ObjectPanel'

type Pose = { yaw: number; elevation: number; time: number }
type GalleryBatch = { files: File[]; uploaded: number; review: number }

function cameraPose(event: DeviceOrientationEvent): Pose | null {
  const { alpha, beta, gamma } = event
  if (alpha === null || beta === null || gamma === null) return null
  const rad = Math.PI / 180
  const b = beta * rad, g = gamma * rad
  // Project the rear camera's optical axis onto the horizontal plane.
  const x = -Math.sin(g), y = Math.sin(b) * Math.cos(g)
  if (Math.hypot(x, y) < .13) return null
  return {
    yaw: Math.atan2(x, y) / rad - alpha,
    elevation: Math.asin(Math.cos(b) * Math.cos(g)) / rad,
    time: performance.now(),
  }
}

function getSector(pose: Pose, reference: number) {
  const direction = Math.round((reference - pose.yaw) / 45 + 16) % 8
  return String(direction * 3 + (pose.elevation < -15 ? 0 : pose.elevation > 20 ? 2 : 1))
}

function still(a: Detection | null, b: Detection) {
  if (a?.state !== 'ok' || b.state !== 'ok' || !a.outline || !b.outline) return false
  const bounds = (p: [number, number][]) => {
    const x = p.map(point => point[0]), y = p.map(point => point[1])
    return [Math.min(...x), Math.max(...x), Math.min(...y), Math.max(...y)]
  }
  const last = bounds(a.outline)
  return bounds(b.outline).every((edge, i) => Math.abs(edge - last[i]) < .045)
}

export function CapturePage() {
  const id = window.location.pathname.split('/').pop() ?? ''
  const video = useRef<HTMLVideoElement>(null)
  const pose = useRef<Pose | null>(null)
  const origin = useRef<number | null>(null)
  const inFlight = useRef(0)
  const [session, setSession] = useState<Session | null>(null)
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [facing, setFacing] = useState<'environment' | 'user'>('environment')
  const [aspect, setAspect] = useState(0)
  const [message, setMessage] = useState('Oturum açılıyor…')
  const [pending, setPending] = useState(0)
  const [batch, setBatch] = useState<GalleryBatch | null>(null)
  const galleryBusy = batch !== null
  const [opening, setOpening] = useState(false)
  const [connectionFailed, setConnectionFailed] = useState(false)
  const [attempt, retry] = useState(0)
  const [auto, setAuto] = useState(false)
  const [detection, setDetection] = useState<Detection | null>(null)
  const [offline, setOffline] = useState(false)
  const [angle, setAngle] = useState('sensor')
  const [sensorAngle, setSensorAngle] = useState<string | null>(null)
  const isObject = session?.kind === 'object'
  const path = sessionPath(id) + '/reconstruction'
  const [target, setTarget] = useState<Target>()
  useEffect(() => {
    if (!isObject) return
    let active = true, timer = 0
    let token = ''
    async function poll() {
      try {
        const info = await (await request(path)).json()
        if (!active) return
        const next = info.target?.token ?? ''
        if (token !== next) {
          token = next
          setAuto(false)
          setDetection(null)
          setMessage(token ? 'Yalnızca seçili bölgeyi çek.' : 'Bölge çekimi bitti. Otomatik tarama kapalı.')
        }
        setTarget(info.target)
      } catch { if (active) setAuto(false) }
      if (active) timer = window.setTimeout(poll, 1500)
    }
    void poll()
    return () => { active = false; window.clearTimeout(timer) }
  }, [isObject, path])

  useEffect(() => {
    let active = true
    setConnectionFailed(false)
    setMessage('Oturum açılıyor…')
    request(sessionPath(id)).then(r => r.json()).then((s: Session) => {
      if (!active) return
      setSession(s)
      setMessage(s.kind === 'object' ? 'Başlatınca önizlemeler sunucuya gönderilir ve uygun kareler otomatik kaydedilir.' : 'Belgenin dört köşesini de kadraja al.')
    }).catch(e => {
      if (active) {
        setMessage(e.message)
        setConnectionFailed(true)
      }
    })
    return () => { active = false }
  }, [id, attempt])

  useEffect(() => {
    if (!stream) return
    const track = stream.getVideoTracks()[0]
    const disconnected = () => {
      setAuto(false)
      setAspect(0)
      setDetection(null)
      setStream(null)
      setMessage('Kamera bağlantısı kesildi. Kamerayı yeniden açabilirsin.')
    }
    if (video.current) video.current.srcObject = stream
    track?.addEventListener('ended', disconnected)
    if (!track || track.readyState === 'ended') disconnected()
    return () => {
      track?.removeEventListener('ended', disconnected)
      stream.getTracks().forEach(item => item.stop())
    }
  }, [stream])

  useEffect(() => {
    if (!stream || !isObject || facing === 'user') return
    const update = (event: DeviceOrientationEvent) => { pose.current = cameraPose(event) }
    window.addEventListener('deviceorientation', update)
    const timer = window.setInterval(() => {
      const p = pose.current
      setSensorAngle(p && performance.now() - p.time < 3000 ? getSector(p, origin.current ?? p.yaw) : null)
    }, 350)
    return () => {
      window.removeEventListener('deviceorientation', update)
      window.clearInterval(timer)
      pose.current = null
      setSensorAngle(null)
    }
  }, [stream, isObject, facing])

  const start = async (side: 'environment' | 'user') => {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setMessage('Canlı çekim için QR bağlantısını HTTPS ile aç. Buradan fotoğraf da seçebilirsin.')
      return
    }
    setOpening(true)
    setAuto(false)
    setAspect(0)
    setDetection(null)
    setOffline(false)
    setFacing(side)
    stream?.getTracks().forEach(track => track.stop())
    setStream(null)
    try {
      const sensor = window.DeviceOrientationEvent as typeof DeviceOrientationEvent & { requestPermission?: () => Promise<string> }
      if (isObject && sensor?.requestPermission && side === 'environment') {
        await sensor.requestPermission().catch(() => 'denied')
      }
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: side, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      })
      setStream(media)
      const scanning = isObject && !target && side === 'environment' && (!stream || auto)
      setAuto(scanning)
      setMessage(target ? 'İşaretli alanı çek.' : !isObject ? 'Belgenin köşelerini kadraja al.' : scanning
        ? 'Nesnenin çevresinde küçük adımlarla ilerle. Her açıda kısa süre sabit tut.'
        : 'Tek tek çekebilir veya otomatik taramayı açabilirsin.')
    } catch {
      setMessage('Kamera açılamadı. Tarayıcının kamera iznini kontrol et veya fotoğraf seç.')
    } finally { setOpening(false) }
  }

  const shoot = async (automatic: boolean, file?: File) => {
    if (!session || galleryBusy || inFlight.current >= (isObject && !target ? 2 : 1) || (!file && !video.current)) return
    const p = pose.current
    let sector = 'upload'
    if (isObject && angle !== 'sensor') sector = angle
    else if (!file && isObject && p && performance.now() - p.time < 3000) {
      origin.current ??= p.yaw
      sector = getSector(p, origin.current)
    }
    setPending(++inFlight.current)
    try {
      const image = file ? (isObject ? await compact(file) : file)
        : await jpeg(video.current!, isObject ? 1920 : 2560, isObject ? .9 : .92)
      if (target) {
        setMessage('Bölge eşleştiriliyor…')
        await retake(path, target, image)
        setMessage('Model güncellendi. Başka bir açıdan tekrar çekebilirsin.')
        return
      }
      const next = await capture(id, image, sector, automatic)
      setSession(newer(next))
      if (!next.view) setMessage(next.captures + ' sayfa kaydedildi.')
      else if (next.view.state === 'ok') setMessage('Kaydedildi. Yeni bir açıya geç.')
      else setMessage(states[next.view.state] + '.')
    } catch (e) {
      setMessage((e as Error).message)
      setAuto(false)
    } finally { setPending(--inFlight.current) }
  }
  const shootRef = useRef(shoot)
  useEffect(() => { shootRef.current = shoot })

  async function uploadGallery({ files, uploaded, review }: GalleryBatch) {
    if (!session || !files.length || inFlight.current || target) return
    setAuto(false)
    setDetection(null)
    setBatch({ files, uploaded, review })
    setPending(++inFlight.current)
    let index = uploaded
    try {
      // Send one at a time so page order is stable and only one bitmap is decoded.
      for (; index < files.length; index++) {
        const file = files[index]
        setMessage(`${index + 1} / ${files.length} · Fotoğraf yükleniyor…`)
        const next = await capture(id, isObject ? await compact(file) : file)
        setSession(newer(next))
        if (next.view && next.view.state !== 'ok') review++
      }
      setBatch(null)
      setMessage(`${files.length} fotoğraf yüklendi.` + (review ? ` ${review} kareyi kontrol et.` : ''))
    } catch (error) {
      setBatch({ files, uploaded: index, review })
      setMessage(`${files[index].name} yüklenemedi. ${(error as Error).message}`)
    } finally {
      setPending(--inFlight.current)
    }
  }

  useEffect(() => {
    if (!stream || !isObject || !aspect || target || galleryBusy) return
    let stopped = false, timer = 0, lastShot = 0
    let last: Detection | null = null
    const observe = async () => {
      if (stopped) return
      const startTime = performance.now()
      let interval = 320
      try {
        if (document.hidden || !video.current || video.current.readyState < 2 || inFlight.current >= 2) {
          last = null
          return
        }
        const form = new FormData()
        form.append('file', await jpeg(video.current, 432, .72), 'preview.jpg')
        if (stopped) return
        const res = await request(sessionPath(id) + '/preview', { method: 'POST', body: form }, 4000)
        const current: Detection = await res.json()
        if (stopped) return
        setOffline(false)
        setDetection(current)
        if (auto && inFlight.current === 0 && still(last, current) && performance.now() - lastShot > 1250) {
          lastShot = performance.now()
          void shootRef.current(true)
          last = null
        } else last = current
      } catch {
        interval = 1800
        last = null
        if (!stopped) { setOffline(true); setDetection(null) }
      } finally {
        // At most one outstanding preview. Slow links drop frames instead of queuing them.
        if (!stopped) timer = window.setTimeout(observe, Math.max(70, interval - (performance.now() - startTime)))
      }
    }
    void observe()
    return () => { stopped = true; window.clearTimeout(timer) }
  }, [id, stream, isObject, aspect, auto, !!target, galleryBusy])

  const direction = angle === 'sensor' ? sensorAngle : angle
  const nextSector = session && Array.from({ length: 24 }, (_, i) => ((i % 8) * 3 + [1, 2, 0][Math.floor(i / 8)]))
    .find(n => !session.sectors.includes(String(n)))

  return <main className="capture-page">
    <header className="capture-top">
      <a className="brand" href="/"><span className="brand-mark"><ScanLine size={17}/></span> tarayıcı<span className="brand-period">.</span></a>
      <span>{isObject ? '3D OBJE TARAMA' : 'BELGE TARAMA'}</span>
    </header>
    {window.isSecureContext && <div className="camera-stage">
      {stream ? <>
        <div className="viewfinder" style={aspect ? { aspectRatio: aspect, width: 'min(100%, ' + 54 * aspect + 'dvh)' } : { width: '100%' }}>
          <video ref={video} playsInline autoPlay muted onLoadedMetadata={e => {
            const v = e.currentTarget
            if (v.videoHeight) setAspect(v.videoWidth / v.videoHeight)
          }} onResize={e => {
            const v = e.currentTarget
            if (v.videoHeight) setAspect(v.videoWidth / v.videoHeight)
          }}/>
          {isObject && detection?.outline ? <Outline detection={detection}/> : <div className="camera-frame"><i/><i/><i/><i/></div>}
        </div>
        <button className="flip-button" disabled={galleryBusy} onClick={() => start(facing === 'user' ? 'environment' : 'user')} aria-label="Kamerayı değiştir"><RotateCcw size={18}/></button>
        {isObject && !target && !galleryBusy && <span className="live-guide">{offline ? 'Önizleme gecikti. Tekrar bağlanılıyor…' :
          detection ? states[detection.state] : 'Obje aranıyor…'}</span>}
      </> : <div className="camera-empty"><Camera size={36}/><span>{opening ? 'Kamera açılıyor…' : 'Telefon kamerası'}</span></div>}
    </div>}
    <div className="capture-info">
      {session && <div className="live"><i/>{isObject ? session.usable + ' kullanılabilir · ' + session.captures + ' fotoğraf' : session.captures + ' sayfa'}
        {pending > 0 && !galleryBusy && ' · ' + pending + ' gönderiliyor'}</div>}
      {target && <Region path={path} target={target}/>}
      <b role="status">{message}</b>
      {batch ? pending === 0 && <div className="camera-controls">
        {!target && <button className="primary" onClick={() => uploadGallery(batch)}>Kalanları yükle ({batch.files.length - batch.uploaded})</button>}
        <button className="upload-button" onClick={() => {
          setBatch(null)
          setMessage('Yüklenen fotoğraflar kaydedildi. Kalanlar iptal edildi.')
        }}>Kalanları iptal et</button>
      </div> : <div className="camera-controls">
        {connectionFailed ? <button className="primary" onClick={() => retry(n => n+1)}>Yeniden bağlan</button>
          : !window.isSecureContext ? <small>Canlı önizleme için HTTPS gerekir. Aşağıdan fotoğraf çekebilir veya yükleyebilirsin.</small>
          : !stream ? <button className="primary" disabled={!session || opening} onClick={() => start(facing)}><Camera size={18}/> {isObject && !target && facing === 'environment' ? 'Taramayı başlat' : 'Kamerayı aç'}</button>
          : <>
            <button className="shutter" aria-label="Fotoğraf çek" disabled={!aspect || target?.busy || pending >= (isObject && !target ? 2 : 1)} onClick={() => shoot(false)}><span/></button>
            {isObject && !target && <button className="auto-button" aria-pressed={auto} onClick={() => {
              setAuto(!auto)
              setMessage(auto ? 'Otomatik tarama durdu.' : 'Her yeni açıda kısa süre sabit tut. Benzer kareler atlanır.')
            }}>{auto ? <Pause size={15}/> : <Play size={15}/>}{auto ? 'Durdur' : 'Otomatik tara'}</button>}
          </>}
      </div>}
      {session && isObject && !target && !galleryBusy && <div className="direction-picker">
        <label>Kamera yönü
          <select value={angle} onChange={e => setAngle(e.target.value)}>
            <option value="sensor">{sensorAngle !== null ? 'Sensör · ' + sectorName(+sensorAngle) : 'Otomatik · sensör bekleniyor'}</option>
            <option value="upload">Objeyi çeviriyorum</option>
            {Array.from({ length: 24 }, (_, i) => <option key={i} value={i}>{sectorName(i)}{session.sectors.includes(String(i)) ? ' ✓' : ''}</option>)}
          </select>
        </label>
        <small>{!direction || direction === 'upload' ? 'Görüntüden algılama açık. İstersen yönü elle seçebilirsin.' :
          session.sectors.length + '/24 yön' + (nextSector != null ? ' · Öneri ' + sectorName(nextSector) : ' · Tümü kaydedildi')}</small>
      </div>}
      {session && !galleryBusy && !window.isSecureContext && <label className="upload-button"><Camera size={16}/> Telefonla fotoğraf çek
        <input type="file" accept="image/*" capture="environment" disabled={pending > 0}
          onChange={e => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void shoot(false, file) }}/>
      </label>}
      {session && !galleryBusy && <label className="upload-button"><Upload size={16}/> {target ? 'Bölge fotoğrafı seç' : 'Galeriden fotoğraf seç'}
        <input type="file" accept="image/jpeg,image/png,image/webp" multiple={!target} disabled={pending > 0 || opening || target?.busy}
          onClick={() => setAuto(false)}
          onChange={e => {
            const files = Array.from(e.currentTarget.files ?? [])
            e.currentTarget.value = ''
            if (!files.length) return
            if (target || files.length === 1) void shoot(false, files[0])
            else void uploadGallery({ files, uploaded: 0, review: 0 })
          }}/>
      </label>}
      {session && !target && !galleryBusy && <small>Birden fazla fotoğraf seçebilirsin.</small>}
      {session && !auto && pending === 0 && !!session.captures &&
        <a className="session-code" href={'/#' + id}>{isObject ? 'Modeli aç ve düzelt' : 'Kenarları düzenle ve önizle'} ↗</a>}
    </div>
  </main>
}
