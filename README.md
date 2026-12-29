# Fake Social Intelligence v3 — Phase 1

This is a separate research workspace. It does **not** modify the existing v2 application.

## Phase 1 goals

* Register real dataset candidates and record provenance/access conditions.
* Define a conservative, platform-neutral intake contract.
* Validate raw CSV datasets without changing their contents.
* Keep raw files, normalized outputs, reports, and source metadata separate.
* Do not train models or claim performance in Phase 1.

## Folder layout

```text
fake\_social\_intelligence\_v3\_phase1/
  config/dataset\_registry.yaml
  data/raw/{x,instagram,facebook}/
  data/processed/
  reports/validation/
  src/data/validate\_dataset.py
  docs/DATASET\_POLICY.md
  docs/DATASET\_INTAKE\_TEMPLATE.md
  requirements-phase1.txt
```

## Setup (Windows PowerShell)

```powershell
cd path\\to\\fake\_social\_intelligence\_v3\_phase1
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements-phase1.txt
```

## Validate a CSV

First copy a dataset into the appropriate `data/raw/<platform>/` folder. Then run:

```powershell
python src/data/validate\_dataset.py `
  --input data/raw/x/my\_dataset.csv `
  --platform x `
  --dataset-id my\_dataset `
  --id-column user\_id `
  --label-column label `
  --label-map '{"human":0,"bot":1}'
```

The label map is optional. If omitted, labels must already be numeric 0/1. Use the mapping only when the dataset's documentation explicitly defines those meanings. The script writes a JSON report under `reports/validation/` and does not edit the input CSV.

## Canonical intake fields

Only `account\_id`, `platform`, `label`, `dataset\_id`, and `label\_source` are standardized by this first intake tool. All original feature columns are retained as-is in the raw dataset. Feature mapping is deliberately postponed until the source schema has been reviewed.

## Important research safeguards

* Do not mix synthetic v2 demo data into real-data evaluation.
* Do not infer missing labels or relabel accounts based on model predictions.
* Record whether labels mean bot/human, fake/real, spam/legitimate, or another construct. These are not automatically interchangeable.
* Record collection date, platform/API era, sampling method, licence/terms, citation, and known limitations.
* Never claim cross-platform generalization unless a compatible, independent test dataset exists for the target platform.
* A dataset being publicly downloadable does not automatically grant redistribution or unrestricted use rights.

