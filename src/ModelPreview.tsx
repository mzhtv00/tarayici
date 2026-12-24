import { useEffect, useRef, useState } from 'react'
import { Rotate3D, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react'
import {
  Color, Float32BufferAttribute, Raycaster, Vector2, DirectionalLight, DoubleSide, HemisphereLight, Mesh, MeshStandardMaterial,
  OrthographicCamera, Scene, Vector3, WebGLRenderer,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'

import type { Target } from './Region'

function viewer(root: HTMLDivElement, select: (face: number) => void) {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  root.appendChild(renderer.domElement)
  const scene = new Scene()
  const camera = new OrthographicCamera(-1, 1, 1, -1, .01, 20)
  camera.up.set(0, 0, 1)
  camera.position.set(3.5, -3, 2.5)
  const controls = new OrbitControls(camera, renderer.domElement)
  controls.enablePan = controls.enableZoom = false
  controls.update()
  const material = new MeshStandardMaterial({ color: 0xa1c375, roughness: .61, side: DoubleSide })
  const model = new Mesh(undefined, material)
  const light = new DirectionalLight(0xfff8e9, 2.5)
  light.position.set(-3, -4, 4)
  const rim = new DirectionalLight(0xdceaff, 2.1)
  rim.position.set(-3, 4, 2)
  scene.add(model, light, rim, new HemisphereLight(0xf4fff5, 0xb8bcb4, .98))
  const draw = () => renderer.render(scene, camera)
  controls.addEventListener('change', draw)
  const observer = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = root
    if (!w || !h) return
    renderer.setSize(w, h)
    const scale = 1.13 / Math.min(w, h)
    camera.left = -(camera.right = scale * w)
    camera.bottom = -(camera.top = scale * h)
    camera.updateProjectionMatrix()
    draw()
  })
  observer.observe(root)
  const canvas = renderer.domElement
  let start: Vector2 | null = null
  canvas.onpointerdown = e => { start = e.isPrimary && !e.button ? new Vector2(e.clientX, e.clientY) : null }
  canvas.onpointerup = e => {
    if (!start || start.distanceTo(new Vector2(e.clientX, e.clientY)) > 5 || !material.vertexColors) return
    start = null
    const rect = canvas.getBoundingClientRect()
    const ray = new Raycaster()
    ray.setFromCamera(new Vector2(2 * (e.clientX - rect.left) / rect.width - 1, 1 - 2 * (e.clientY - rect.top) / rect.height), camera)
    const hit = ray.intersectObject(model)[0]
    if (hit?.faceIndex != null) select(hit.faceIndex)
  }
  return {
    update(data: ArrayBuffer) {
      const geometry = new STLLoader().parse(data)
      geometry.center()
      geometry.computeBoundingSphere()
      const size = geometry.boundingBox!.getSize(new Vector3())
      model.geometry.dispose()
      model.geometry = geometry
      model.scale.setScalar(1 / geometry.boundingSphere!.radius)
      draw()
      return size.toArray().map(n => Number(n.toFixed(1))).join(' × ') + ' mm'
    },
    paint(scores?: Uint8Array, visible?: boolean, face?: number, radius = 0) {
      const geometry = model.geometry
      const pos = geometry.getAttribute('position')
      if (!scores || pos.count !== scores.length * 3) {
        if (material.vertexColors) {
          material.vertexColors = false
          material.color.set(0xa1c375)
          material.needsUpdate = true
          draw()
        }
        return
      }
      const colors = new Float32Array(pos.count * 3)
      const green = new Color(0xa1c375), red = new Color(0xff372c), gold = new Color(0xffcc32)
      const point = new Vector3(), center = new Vector3()
      if (face != null) {
        for (let i = 0; i < 3; i++) center.add(point.fromBufferAttribute(pos, face * 3 + i))
        center.divideScalar(3)
      }
      const r = radius * geometry.boundingBox!.getSize(point).y
      for (let i = 0; i < pos.count; i++) {
        const distance = face == null ? Infinity : point.fromBufferAttribute(pos, i).distanceToSquared(center)
        const selected = distance < r*r && (distance > .85*r*r || distance < .009*r*r)
        const color = selected ? gold : visible && scores[Math.floor(i / 3)] < 90 ? red : green
        color.toArray(colors, i * 3)
      }
      geometry.setAttribute('color', new Float32BufferAttribute(colors, 3))
      material.color.set(0xffffff)
      material.vertexColors = true
      material.needsUpdate = true
      draw()
    },
    reset() { controls.reset(); controls.enablePan = false },
    zoom(factor: number) {
      camera.zoom = Math.min(4, Math.max(.65, camera.zoom * factor))
      controls.enablePan = camera.zoom > 1
      camera.updateProjectionMatrix()
      draw()
    },
    dispose() {
      observer.disconnect()
      controls.dispose()
      model.geometry.dispose()
      material.dispose()
      renderer.dispose()
      renderer.domElement.remove()
    },
  }
}

type Props = { data: ArrayBuffer; scores?: Uint8Array; visible?: boolean; target?: Target; onPick?: (face: number) => void }

export default function ModelPreview({ data, scores, visible, target, onPick }: Props) {
  const pick = useRef(onPick)
  useEffect(() => { pick.current = onPick })
  const root = useRef<HTMLDivElement>(null)
  const scene = useRef<ReturnType<typeof viewer> | null>(null)
  const [size, setSize] = useState('')
  const [unsupported, setUnsupported] = useState(false)
  useEffect(() => {
    try {
      scene.current = viewer(root.current!, face => pick.current?.(face))
    } catch {
      setUnsupported(true)
    }
    return () => { scene.current?.dispose(); scene.current = null }
  }, [])
  useEffect(() => {
    if (scene.current) setSize(scene.current.update(data))
  }, [data])
  useEffect(() => {
    scene.current?.paint(scores, visible, target?.face, target?.radius)
  }, [data, scores, visible, target?.face, target?.radius])

  if (unsupported) return <div className="model-message">3D önizleme için WebGL gerekli. STL dosyasını indirebilirsin.</div>
  return <>
    <div ref={root} className="model-canvas" aria-label="3D model, döndürmek için sürükle"/>
    <span className="model-size">{size}</span>
    <button className="reset-camera" title="İlk açıya dön" aria-label="İlk açıya dön" onClick={() => scene.current?.reset()}><RotateCcw size={17}/></button>
    <button className="reset-camera zoom-in" aria-label="Modeli yakınlaştır" onClick={() => scene.current?.zoom(1.3)}><ZoomIn size={17}/></button>
    <button className="reset-camera zoom-out" aria-label="Modeli uzaklaştır" onClick={() => scene.current?.zoom(1 / 1.3)}><ZoomOut size={17}/></button>
    <span className="orbit-hint"><Rotate3D size={16}/>Sürükleyerek döndür</span>
  </>
}
