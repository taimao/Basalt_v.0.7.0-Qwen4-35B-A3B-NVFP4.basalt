# 启动 Basalt 0.7.0 + Qwen4-35B-A3B（512K 上下文）
# 用法：.\launch-512k.ps1 -BasaltDir "E:\AI\basalt-v0.7.0-windows-x64" -ModelDir "E:\AI Models\Basalt"
param(
  [string]$BasaltDir = 'E:\AI\basalt-v0.7.0-windows-x64',
  [string]$ModelDir  = 'E:\AI Models\Basalt',
  [int]$Port = 8090
)
$pack = Join-Path $ModelDir 'Qwen4-35B-A3B-NVFP4.basalt'
if (-not (Test-Path $pack)) { throw "missing pack: $pack" }
$dlls = @('cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll')
foreach ($d in $dlls) {
  if (-not (Test-Path (Join-Path $BasaltDir "bin\$d"))) {
    Write-Warning "missing CUDA DLL: bin\$d (put the CUDA 13 runtime DLLs in bin\ or PATH)"
  }
}
Push-Location $BasaltDir
try {
  & .\bin\basalt.exe serve $pack `
    --python python `
    --max-context 524288 `
    --kv int8 `
    --vram-reserve-mib 1536 `
    --max-running 1 `
    --port $Port
} finally {
  Pop-Location
}
