param([switch]$Cpu, [switch]$OpenBrowser)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
$previousUrl = $env:SCAN_PUBLIC_URL
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OCR_OLLAMA_URL = 'http://host.docker.internal:11434'
$env:SCAN_FACE_URL = $env:OCR_OLLAMA_URL
function Test-LocalModelServer {
    try {
        $tags = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
        return ($null -ne $tags.models)
    } catch { return $false }
}
function Start-LocalModelServer {
    $exe = Get-Command ollama.exe -ErrorAction SilentlyContinue
    if (!$exe) { return $false }
    # Only replace an unresponsive local Ollama listener, never other port owners.
    $listeners = Get-NetTCPConnection -State Listen -LocalPort 11434 -ErrorAction SilentlyContinue
    foreach ($owner in ($listeners | Select-Object -ExpandProperty OwningProcess -Unique)) {
        $proc = Get-Process -Id $owner -ErrorAction SilentlyContinue
        if ($proc -and $proc.Path -eq $exe.Source -and !(Test-LocalModelServer)) {
            Stop-Process -InputObject $proc -Force -ErrorAction SilentlyContinue
        }
    }
    if (!(Test-LocalModelServer)) {
        Start-Process -FilePath $exe.Source -ArgumentList 'serve' -WindowStyle Hidden
    }
    for ($i=0; $i -lt 8; $i++) {
        Start-Sleep -Seconds 1
        if (Test-LocalModelServer) { return $true }
    }
    return $false
}
function Wait-Scanner {
    for ($i=0; $i -lt 15; $i++) {
        try {
            if ((Invoke-RestMethod 'http://127.0.0.1:8080/api/health' -TimeoutSec 2).ok) { return $true }
        } catch {}
        Start-Sleep -Seconds 1
    }
    return $false
}
try {
    Write-Host '[1/4] Docker Desktop kontrol ediliyor...'
    $ErrorActionPreference = 'Continue'
    docker info --format '{{.ServerVersion}}' 2>&1 | Out-Null
    $ErrorActionPreference = 'Stop'
    if ($LASTEXITCODE -ne 0) {
        docker desktop start --timeout 120
        if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop baslatilamadi.' }
    }
    $compose = @('compose', '-f', 'docker-compose.yml')
    if (!$Cpu) { $compose += @('-f', 'docker-compose.gpu.yml') }
    if (!$previousUrl -and !((Test-Path .env) -and (Select-String -Path .env -Pattern '^\s*SCAN_PUBLIC_URL\s*=\s*\S' -Quiet))) {
        $lan = [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces() |
            Where-Object { $_.OperationalStatus -eq 'Up' -and $_.GetIPProperties().GatewayAddresses.Count -gt 0 } |
            Sort-Object { if ($_.NetworkInterfaceType -eq 'Wireless80211') { 0 } else { 1 } } |
            ForEach-Object { $_.GetIPProperties().UnicastAddresses } |
            ForEach-Object { $_.Address.IPAddressToString } |
            Where-Object { $_ -match '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)' } |
            Select-Object -First 1
        if ($lan) { $env:SCAN_PUBLIC_URL = "http://${lan}:8080" }
    }
    Write-Host '[2/4] Ollama kontrol ediliyor...'
    $online = Test-LocalModelServer
    if (!$online) { $online = Start-LocalModelServer }
    Write-Host '[3/4] Tarayici aciliyor...'
    docker @compose up -d --no-build --pull never
    if ($LASTEXITCODE -ne 0) { throw 'Yerel imaj bulunamadi veya servis acilamadi. README dosyasindaki Docker kurulumunu kontrol et.' }
    $url = 'http://localhost:8080'
    if (!(Wait-Scanner)) {
        Write-Host 'Baglanti yenileniyor...'
        docker @compose restart backend web
        if (!(Wait-Scanner)) { throw 'Uygulama yanit vermedi. Docker Desktop durumunu kontrol edin.' }
    }
    Write-Host "Uygulama hazir: $url"
    if ($OpenBrowser) { Start-Process $url }
    Write-Host '[4/4] Docker icinden yapay zeka deneniyor...'
    $checkModel = @'
import os, json, urllib.request
try:
    for url,model in sorted({(os.environ['OCR_OLLAMA_URL'],os.getenv('OCR_MODEL','qwen3.5:4b')),
                             (os.environ['SCAN_FACE_URL'],'qwen3.5:4b')}):
        with urllib.request.urlopen(url+'/api/tags',timeout=5) as response:
            if not any(m['name']==model for m in json.load(response)['models']):
                print('Eksik model: '+model)
                raise SystemExit(2)
        body=dict(model=model,stream=False,think=False,prompt='Reply OK',options=dict(num_predict=5,num_ctx=2048))
        with urllib.request.urlopen(url+'/api/generate',json.dumps(body).encode(),timeout=60) as response:
            if not json.load(response).get('done'):
                raise SystemExit(1)
        print('Ollama hazir: '+model)
except (OSError,ValueError,KeyError) as exc:
    print('Ollama:',exc)
    raise SystemExit(1)
'@
    $aiReady = $false
    if ($online) {
        $checkModel | docker @compose exec -T backend python -
        $aiReady = $LASTEXITCODE -eq 0
        if (!$aiReady -and $LASTEXITCODE -ne 2) {
            if (!(Test-LocalModelServer)) { $online = Start-LocalModelServer }
            docker @compose restart backend web
            if (Wait-Scanner) {
                $checkModel | docker @compose exec -T backend python -
                $aiReady = $LASTEXITCODE -eq 0
            }
        }
    }
    if (!$Cpu) { docker @compose exec -T backend nvidia-smi --query-gpu=name --format=csv }
    if ($env:SCAN_PUBLIC_URL) { Write-Host "Telefon: $env:SCAN_PUBLIC_URL" }
    Write-Host 'Canli telefon kamerasi icin uygulamayi HTTPS adresinden ac.'
    if (!$aiReady) { throw 'Yapay zeka hazir degil. Uygulama aciksa goruntu PDF secenegini kullanabilirsiniz.' }
    Write-Host 'Sunuma hazir.' -ForegroundColor Green
}
finally { $env:SCAN_PUBLIC_URL = $previousUrl; Pop-Location }
