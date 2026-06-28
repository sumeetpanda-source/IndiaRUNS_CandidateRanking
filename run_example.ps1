$ErrorActionPreference = "Stop"
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"

python -m candidate_ranker.cli `
  --candidates (Join-Path $PSScriptRoot "examples/candidates.csv") `
  --job (Join-Path $PSScriptRoot "examples/job_description.txt") `
  --output (Join-Path $PSScriptRoot "output/ranked_candidates.csv") `
  --details (Join-Path $PSScriptRoot "output/ranking_details.json") `
  --job-profile (Join-Path $PSScriptRoot "output/job_profile.json") `
  --as-of 2026-06-28
