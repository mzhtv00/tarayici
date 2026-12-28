export const API = import.meta.env.VITE_API_URL ?? '/api'
export type Kind = 'document' | 'object'
export type Session = {
  id: string
  kind: Kind
  captures: number
  usable: number
  sectors: string[]
  revision?: number
  selection?: { top: number; side: number; front: number | null; rotations: number[]; length_mm: number; automatic?: boolean }
}
export type Detection = {
  segmenter?: 'birefnet'
  state: 'ok' | 'empty' | 'small' | 'clipped' | 'blur' | 'duplicate'
  outline?: [number, number][]
  holes?: [number, number][][]
  similar?: number
}
export type View = Detection & {
  number: number
  sector: string | null
  size: [number, number]
  corrected?: boolean
  revision?: number
}
export const states = {
  ok: 'Obje algılandı',
  empty: 'Objeyi ortala ve sade bir zemin kullan',
  clipped: 'Biraz uzaklaş, obje kenara taşıyor',
  small: 'Daha yüksek çözünürlükte bir fotoğraf seç',
  blur: 'Telefonu sabit tut ve yeniden odakla',
  duplicate: 'Benzer kare var, açıyı değiştir',
}
export const headings = ['Ön', 'Ön sağ', 'Sağ', 'Arka sağ', 'Arka', 'Arka sol', 'Sol', 'Ön sol']
export const levels = ['alt', 'orta', 'üst']
export const sectorName = (i: number) => headings[Math.floor(i / 3)] + ' · ' + levels[i % 3]
export const sessionPath = (id: string) => API + '/sessions/' + id

export function newer(next: Session) {
  return (prev: Session | null) => {
    if (!prev) return next
    if (prev.id !== next.id || prev.captures > next.captures || (prev.revision ?? 0) > (next.revision ?? 0)) return prev
    if (next.kind !== 'object') return next
    // Capture responses omit the saved view selection. Polls carry the latest one.
    const selection = next.selection ?? prev.selection
    if (prev.captures === next.captures && prev.revision === next.revision &&
        JSON.stringify(selection) === JSON.stringify(prev.selection)) return prev
    return { ...next, selection }
  }
}

export async function request(path: string, options: RequestInit = {}, timeout = 20000) {
  const control = new AbortController()
  const timer = window.setTimeout(() => control.abort(), timeout)
  try {
    const response = await fetch(path, { ...options, signal: control.signal, cache: 'no-store' })
    if (!response.ok) {
      const data = await response.json().catch(() => ({}))
      throw new Error(typeof data.detail === 'string' ? data.detail : 'İstek tamamlanamadı (' + response.status + ').')
    }
    return response
  } catch (error) {
    if (control.signal.aborted) throw new Error('Bağlantı zaman aşımına uğradı. Yeniden dene.')
    if (error instanceof TypeError) throw new Error('Sunucuya ulaşılamadı. Bağlantını kontrol et.')
    throw error
  } finally {
    window.clearTimeout(timer)
  }
}

export async function capture(id: string, photo: Blob, sector = 'upload', automatic = false) {
  const form = new FormData()
  form.append('file', photo, photo instanceof File ? photo.name : 'capture.jpg')
  form.append('sector', sector)
  form.append('automatic', String(automatic))
  const response = await request(sessionPath(id) + '/captures', { method: 'POST', body: form }, 90000)
  return await response.json() as Session & { view?: Detection }
}

export function jpeg(source: HTMLVideoElement | ImageBitmap, limit: number, quality: number) {
  const width = 'videoWidth' in source ? source.videoWidth : source.width
  const height = 'videoHeight' in source ? source.videoHeight : source.height
  if (!width || !height) throw new Error('Kamera görüntüsü henüz hazır değil.')
  const ratio = Math.min(1, limit / Math.max(width, height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(width * ratio))
  canvas.height = Math.max(1, Math.round(height * ratio))
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('Görüntü işlenemedi.')
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height)
  return new Promise<Blob>((resolve, reject) => canvas.toBlob(
    blob => blob ? resolve(blob) : reject(new Error('Fotoğraf kaydedilemedi.')), 'image/jpeg', quality))
}

export async function compact(file: File) {
  if (!window.createImageBitmap || file.size < 200_000) return file
  const bitmap = await createImageBitmap(file).catch(() => null)
  if (!bitmap) return file
  try {
    const reduced = await jpeg(bitmap, 1920, .9)
    return reduced.size < file.size ? reduced : file
  } finally {
    bitmap.close()
  }
}
