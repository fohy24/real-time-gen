# Start the Comfy Desktop install's ComfyUI headless on 127.0.0.1:8189 for scripted use (tools/comfy_client.py).
# - Uses the Desktop app's shared model folders (read-only use).
# - Keeps its own user dir / database / input dir in a scratch folder so the Desktop app's settings are untouched.
# - Writes outputs under this project's characters/ folder.
# Never run this while a real-time benchmark is running (VRAM, timing).
$ErrorActionPreference = "Stop"
$install = Join-Path $env:LOCALAPPDATA "Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI"
$python = Join-Path $install ".venv\Scripts\python.exe"
$models = Join-Path $env:APPDATA "Comfy Desktop\instance-model-paths\inst-1792966235253.yaml"
$project = Split-Path -Parent $PSScriptRoot
$work = Join-Path $env:LOCALAPPDATA "rtg-comfy-headless"
New-Item -ItemType Directory -Force (Join-Path $work "user"), (Join-Path $work "input"), (Join-Path $project "characters") | Out-Null

Set-Location $install
& $python main.py --listen 127.0.0.1 --port 8189 --disable-auto-launch `
    --extra-model-paths-config $models `
    --user-directory (Join-Path $work "user") `
    --input-directory (Join-Path $work "input") `
    --output-directory (Join-Path $project "characters")
