param(
    [switch]$HttpOnly,
    [string]$Device = "auto",
    [string]$LanAddress = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $Root "frontend"
$CacheDir = Join-Path $Root ".cache\lan"
$CertificateDir = Join-Path $CacheDir "cert"

if (!(Test-Path -LiteralPath $PythonExe)) {
    throw "没有找到 $PythonExe，请先创建项目虚拟环境。"
}

if (!(Test-Path -LiteralPath (Join-Path $FrontendDir "dist\index.html"))) {
    Push-Location $Root
    try {
        npm.cmd --prefix frontend ci
        npm.cmd --prefix frontend run build
    } finally {
        Pop-Location
    }
}

$LanConfiguration = Get-NetIPConfiguration |
    Where-Object { $_.IPv4DefaultGateway -and $_.IPv4Address } |
    Select-Object -First 1
if ([string]::IsNullOrWhiteSpace($LanAddress)) {
    $LanAddress = $LanConfiguration.IPv4Address.IPAddress
}
if (!$LanAddress) {
    throw "没有找到局域网 IPv4 地址，请检查网络连接。"
}

$UvicornArgs = @("-m", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000")
if ($HttpOnly) {
    $Origin = "http://$LanAddress`:8000"
    Write-Warning "当前使用 HTTP。浏览器本地 WebGPU 和摄像头通常需要 HTTPS 或 localhost。"
} else {
    $OpenSsl = Get-Command openssl.exe -ErrorAction SilentlyContinue
    if (!$OpenSsl) {
        throw "未找到 openssl.exe。请安装 OpenSSL，或使用 -HttpOnly 启动仅用于服务端推理的 HTTP 地址。"
    }
    New-Item -ItemType Directory -Force -Path $CertificateDir | Out-Null
    $KeyPath = Join-Path $CertificateDir "mask-lan.key"
    $CertPath = Join-Path $CertificateDir "mask-lan.crt"
    $OpenSslArgs = @(
        "req", "-x509", "-nodes", "-newkey", "rsa:2048", "-days", "30",
        "-keyout", $KeyPath, "-out", $CertPath, "-subj", "/CN=$LanAddress",
        "-addext", "subjectAltName=IP:$LanAddress,DNS:localhost,IP:127.0.0.1"
    )
    & $OpenSsl.Source @OpenSslArgs
    if ($LASTEXITCODE -ne 0) {
        throw "局域网 HTTPS 证书生成失败。"
    }
    $Origin = "https://$LanAddress`:8000"
    $UvicornArgs += @("--ssl-keyfile", $KeyPath, "--ssl-certfile", $CertPath)
}

$env:MASK_DEVICE = $Device
$env:MASK_MODEL_ID = "unified_pt"
$env:MASK_ALLOWED_ORIGINS = "$Origin,http://localhost:8000,https://localhost:8000,http://127.0.0.1:8000,https://127.0.0.1:8000"
$env:PYTHONUTF8 = "1"

Write-Host "局域网控制台地址：$Origin/#/image"
Write-Host "服务端模型：unified_pt，设备参数：$Device"
Write-Host "浏览器本地模式可在页面顶部选择 ONNX，并观察 WebGPU 或 WASM CPU 状态。"
Write-Host "首次访问 HTTPS 地址时，队员需要在浏览器中接受本机自签名证书。"

Push-Location $Root
try {
    & $PythonExe @UvicornArgs
} finally {
    Pop-Location
}
