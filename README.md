# Longitudinal Multisystem Health-State Modelling

Research code and final model weights for learning longitudinal, multisystem health states from repeated health examinations and estimating model age and age-gap velocity.

## Repository contents

- `src/`: cohort construction, GRU training, ageing-trajectory analysis, outcome modelling, ablation analysis, NHANES validation and the Streamlit demo.
- `models/multimodal/`: final multimodal GRU weights and inference configuration.
- `models/numeric_only/`: final numeric-only model used for ablation and external validation.

No participant-level data, identifiers, report text, embeddings, figures, tables or training checkpoints are included.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Data configuration

Private input data must remain outside version control. Configure paths with environment variables:

```bash
export HEALTH_STATE_RAW_CSV=/secure/path/raw_examinations.csv
export HEALTH_STATE_DATA_DIR=/secure/path/Dataset
export PATIENT_KEY_SALT='your-private-random-salt'
```

Run the main workflow from the repository root:

```bash
python src/build_longitudinal_visit_table.py
python src/health_state_gru.py
python src/analyze_aging_trajectory.py
python src/analyze_aging_factors.py
```

The training script expects locally generated Qwen3 report embeddings under the private data directory. These embeddings are not distributed.

## Web demo

```bash
streamlit run src/web_app.py
```

The public package does not include the cohort-derived mean report embedding. The demo therefore uses a zero text reference unless a locally generated `mean_report_embedding.npy` is placed in `models/multimodal/web_artifacts/`. This fallback is for technical demonstration and can differ from the full multimodal model.

## Intended use

This repository is for research and reproducibility. It is not a medical device and must not be used for diagnosis, treatment decisions or individual clinical risk communication.
