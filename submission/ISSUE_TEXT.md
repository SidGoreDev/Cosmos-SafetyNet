# Cosmos SafetyNet — Submission Note

## Project

**Cosmos SafetyNet** is a Physical AI safety reasoning demo built on **Cosmos Reason 2 (CR2)**.

It analyzes short warehouse forklift incident videos and produces:
- structured JSON safety assessments
- timestamped incident timelines
- reasoning traces saved as offline artifacts
- a self-contained HTML dashboard for review

## Repository

`https://github.com/SidGoreDev/Cosmos-SafetyNet`

## What is included

- 5 curated forklift safety videos in `data/videos/forklift safety/`
- saved model outputs in `outputs/forklift_vid1_5/per_stream/`
- a self-contained dashboard in `reports/runs/ops_center_view.html`
- source citations in `submission/VIDEO_SOURCES.md`
- reproducible batch entry point in `batch/batch_manifest_forklift_vid1_5.yaml`

## Core constraints

- single-model approach using **CR2** as the reasoning engine
- no secondary CV detector for the core demo
- outputs saved as durable offline artifacts
- reproducible CLI workflow for rerun and review

## Quick review path

```powershell
python -m src.cli dashboard --results .\outputs\forklift_vid1_5\per_stream --videos-dir "data/videos/forklift safety" --out .\reports\runs\ops_center_view.html --title "Cosmos SafetyNet — Forklift Demo"
```

Then open:

`reports/runs/ops_center_view.html`

## Validation

- unit tests: `python -m unittest discover -s tests`
- evaluation report: `outputs/forklift_vid1_5/eval_report.json`

## Notes

- The repository is intentionally trimmed to the submission scope only.
- Internal development material and non-submission datasets were excluded.
