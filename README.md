# wikimedia-project

Teacher-student pipeline for Wikimedia outdoor photo classification.

- Class `1`: image is a real outdoor photo.
- Class `0`: image is not an outdoor photo.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Configure submission identifier in `configs/default.yaml` under `submission.identifier`.

## Required Run Order

1. `notebooks/smart_llm_supervisor.ipynb` if you need to regenerate the processed benchmark artifacts.
2. `notebooks/teacher_pipeline.ipynb`
3. `notebooks/student_pipeline.ipynb`

If `data/processed/validation_benchmark.csv` and `data/processed/validation_benchmark_final_v1.csv` are already present, the teacher and student notebooks can be reproduced without rerunning the OpenAI supervisor notebook.

## Notebook Overview

### `notebooks/smart_llm_supervisor.ipynb`

Builds benchmark artifacts:

- `data/processed/validation_benchmark.csv` (working benchmark)
- `data/processed/validation_benchmark_final_v1.csv` (final labeled subset)
- `data/interim/openai_queue.csv` and `data/interim/openai_queue_filtered.csv` (temporary queue exports)

Behavior:

- Samples candidate images from WIT shards
- Uses OpenAI vision labeling (`gpt-4.1-mini` by default)
- Requires environment variable `OPENAI_WB`
- Applies confidence thresholding before assigning `final_label`

Keep the two processed benchmark CSVs under `data/processed/` versioned if third parties may not have OpenAI access.

### `notebooks/teacher_pipeline.ipynb`

CLIP zero-shot teacher using shared `src` utilities.

- Downloads/caches benchmark images
- Scores against shared outdoor/non-outdoor prompt sets
- Evaluates against `validation_benchmark_final_v1.csv`
- Produces pseudo-labels from unlabeled rows in `validation_benchmark.csv`

Outputs:

- `reports/teacher_validation_predictions.csv`
- `reports/teacher_metrics.json`
- `reports/teacher_disagreements.csv`
- `reports/teacher_pseudo_labels.csv`
- `reports/student_training_data.csv`

### `notebooks/student_pipeline.ipynb`

Lightweight logistic-regression student (kept intentionally simple and local-friendly).

- Loads CLIP model and shared prompt set
- Downloads WIT shard 0 from Hugging Face if it is missing locally
- Samples WIT shard rows excluding final benchmark URLs
- Pseudo-labels with CLIP scores and confidence filtering
- Trains `LogisticRegression` on embeddings
- Validates on final supervisor benchmark
- Downloads the professor test set archive if it is missing locally
- Predicts on test set and writes submission

Outputs:

- `reports/student_model.joblib`
- `reports/student_validation_predictions.csv`
- `reports/test_predictions.csv`
- `reports/submission.txt`

## Package Modules (`src/wikimedia_project`)

| Module | Purpose |
|---|---|
| `baseline.py` | Baseline CLI, image listing, submission writer, archive download/extraction |
| `clip_utils.py` | Shared CLIP loading/scoring/embedding functions |
| `config.py` | YAML config loader |
| `data.py` | Table I/O, parquet slicing, Wikimedia URL + download helpers |
| `prompts.py` | Shared outdoor/non-outdoor prompt constants |
| `reproducibility.py` | Shared random seed setup for Python/NumPy/Torch |
| `submission.py` | Submission file generation from prediction CSV |
| `validation.py` | Benchmark build/evaluation and binary metrics |

## Data Layout

- `data/raw/`: raw inputs and caches (WIT shards, test set, downloaded images)
- `data/interim/`: temporary supervisor queues/predictions/failure logs
- `data/processed/`: benchmark artifacts used by teacher and student notebooks

Main artifacts:

1. `data/processed/validation_benchmark.csv` (tracked working benchmark required by `teacher_pipeline.ipynb`)
2. `data/processed/validation_benchmark_final_v1.csv` (tracked final labeled benchmark required by both teacher and student evaluation)
3. `data/raw/train-00000-of-00330.parquet` (student WIT shard cache; downloaded automatically if missing)
4. `data/raw/test_set/` and `data/raw/test_set.tgz` (student test-set cache; downloaded automatically if missing)
5. `data/raw/images/` (local image cache regenerated on demand)

Generated artifacts that do not need to stay in git:

- `data/interim/*`
- `reports/*`
- downloaded caches under `data/raw/`

## Config Highlights

Key paths and runtime knobs are in `configs/default.yaml`:

- `seed`
- `paths.*` (artifact and dataset paths)
- `submission.identifier`
- `smart_supervisor.*` (OpenAI model, retry, queue limits, threshold)