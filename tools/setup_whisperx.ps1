$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPath = Join-Path $ProjectRoot '.venv-whisperx'

function Ensure-WingetPackage($Id, $CommandName) {
    if (Get-Command $CommandName -ErrorAction SilentlyContinue) {
        Write-Host "[OK] $CommandName is available."
        return
    }

    Write-Host "[Install] $Id"
    winget install --id $Id -e --accept-source-agreements --accept-package-agreements
}

try {
    & py -3.12 --version | Out-Null
}
catch {
    Write-Host '[Install] Python 3.12'
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
}

Ensure-WingetPackage 'Gyan.FFmpeg.Shared' 'ffmpeg'
Ensure-WingetPackage 'OpenJS.NodeJS.LTS' 'node'

if (-not (Test-Path $VenvPath)) {
    Write-Host '[Create] Python 3.12 virtual environment'
    & py -3.12 -m venv $VenvPath
}

$Python = Join-Path $VenvPath 'Scripts\python.exe'
$Requirements = Join-Path $PSScriptRoot 'requirements.txt'
& $Python -m pip install --upgrade pip

# On Windows, plain "pip install torch" gives the CPU-only build, so an NVIDIA GPU
# would never be used. Install a CUDA build first and keep the first one that can
# really compute on this card (cu128 covers newer cards, cu126 older ones).
$TorchVersion = '2.8.0'
$GpuReady = $false
if (Get-Command 'nvidia-smi' -ErrorAction SilentlyContinue) {
    foreach ($Cuda in 'cu128', 'cu126') {
        Write-Host "[Install] PyTorch $TorchVersion ($Cuda) for NVIDIA GPU"
        & $Python -m pip install "torch==$TorchVersion+$Cuda" "torchaudio==$TorchVersion+$Cuda" --index-url "https://download.pytorch.org/whl/$Cuda" --extra-index-url 'https://pypi.org/simple'
        if ($LASTEXITCODE -ne 0) { continue }
        & $Python -c "import torch; x = torch.ones(8, 8, device='cuda'); print('[GPU]', torch.cuda.get_device_name(0), float((x @ x).sum()))"
        if ($LASTEXITCODE -eq 0) { $GpuReady = $true; break }
    }
    if (-not $GpuReady) {
        Write-Host '[Warn] GPU found but PyTorch cannot use it. Update the NVIDIA driver and run this script again. Using CPU for now.'
    }
} else {
    Write-Host '[Info] No NVIDIA GPU found. Using CPU.'
}

# 套件清單集中在 requirements.txt，避免這裡和那邊各寫一份、久了就對不上
& $Python -m pip install -r $Requirements

Write-Host ''
Write-Host '[Done] Environment is ready.'
Write-Host 'Optional: set ANTHROPIC_API_KEY (or OPENAI_API_KEY) to enable automatic Chinese translation.'
Write-Host 'If FFmpeg or Node.js was installed just now, close and reopen PowerShell once before running alignment.'
