param(
    [ValidateSet("fast", "full")]
    [string]$Mode = "fast"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.main --mode $Mode
