# Windows, Python 3.12, Git. Run from the project root.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
function Run([scriptblock]$Action) {
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Action" }
}
Run { cmake -S . -B build }
Run { cmake --build build --config Release }
Run { cmake --install build --config Release --prefix . }
if (-not (Test-Path "upstream/.git")) {
    Run { git clone --depth 1 --branch v1.1 https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real.git upstream }
}
if ((git -C upstream rev-parse HEAD) -ne "f8f60d7bbdba68468c050ef100af02d752ca238e") { throw "Unexpected deployment source revision" }
if (-not (Test-Path "unitree/.git")) {
    Run { git clone --no-checkout --filter=blob:none https://github.com/unitreerobotics/unitree_mujoco.git unitree }
    Run { git -C unitree sparse-checkout set unitree_robots/g1 }
    Run { git -C unitree checkout --detach 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d }
}
if ((git -C unitree rev-parse HEAD) -ne "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d") { throw "Unexpected Unitree revision" }
if (-not (Test-Path ".venv/Scripts/python.exe")) { Run { python -m venv .venv } }
Run { .\.venv\Scripts\python -c "import sys; assert sys.version_info[:2]==(3,12), sys.version" }
Run { .\.venv\Scripts\python -m pip install -r requirements.lock }
Run { .\.venv\Scripts\python fetch_release.py }
