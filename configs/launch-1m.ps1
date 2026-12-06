# 启动 Basalt 0.7.0 + Qwen4-35B-A3B（1M 配置，长文用）
# 注意：16 GB 卡上 prompt 实际上限约 800K；日常请用 launch-512k.ps1。
param(
  [string]$BasaltDir = 'E:\AI\basalt-v0.7.0-windows-x64',
  [string]$ModelDir  = 'E:\AI Models\Basalt',
  [int]$Port = 8090
)
$pack = Join-Path $ModelDir 'Qwen4-35B-A3B-NVFP4.basalt'
if (-not (Test-Path $pack)) { throw "missing pack: $pack" }
Push-Location $BasaltDir
try {
  & .\bin\basalt.exe serve $pack `
    --python python `
    --max-context 1048576 `
    --kv int8 `
    --vram-reserve-mib 352 `
    --max-running 1 `
    --port $Port
} finally {
  Pop-Location
}
