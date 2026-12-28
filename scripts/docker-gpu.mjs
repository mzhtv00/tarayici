import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { lanAddress } from './network.mjs'

const configured = process.env.SCAN_PUBLIC_URL ||
  (existsSync('.env') && /^\s*SCAN_PUBLIC_URL\s*=\s*\S/m.test(readFileSync('.env', 'utf8')))
if (!configured && lanAddress) process.env.SCAN_PUBLIC_URL = 'http://' + lanAddress + ':8080'
const result = spawnSync('docker', ['compose', '-f', 'docker-compose.yml', '-f',
  'docker-compose.gpu.yml', 'up', '--build', '-d'], { stdio: 'inherit' })
if (result.error) throw result.error
process.exitCode = result.status ?? 1
