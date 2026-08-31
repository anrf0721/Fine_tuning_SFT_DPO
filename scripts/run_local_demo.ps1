[CmdletBinding()]
param(
    [string]$SeedId = "cat4_booking_001"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot ".." )).Path
Set-Location $Root

uv run --project $Root python scripts/check_environment.py
uv run --project $Root python scripts/prepare_data.py --limit $Limit
uv run --project $Root python scripts/validate_data.py --require-processed
uv run --project $Root python scripts/local_demo.py --seed-id $SeedId
uv run --project $Root python scripts/evaluate.py --backend rule --output saves/evaluation/local_rule_report.json
