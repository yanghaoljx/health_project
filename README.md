# S-MAC

**System-guided Multimodal Ageing Clock** estimates whole-body and seven system-specific model ages at one examination. Applying the same frozen model to repeated examinations gives longitudinal trajectories. Individual ageing pace is the slope of model age against elapsed time.

This is the seven-system implementation for the S-MAC study. It supersedes an earlier GRU prototype. The eight outputs are one whole-body estimate and seven system estimates. There is no additional “General” system. Weights from the earlier prototype are incompatible.

## Start with the single-examination interface

From the root of this repository, use Python 3.12 in a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install Flask==3.0.3
python -m smac.web.server
```

Open [the local interface](http://127.0.0.1:8766/) and select English or Chinese. Use the system menu to inspect the 70 measurement fields. The default preview starts blank and disables prediction until a compatible checkpoint is available locally.

The optional **chronological age** field is in the comparison panel. The browser uses it to calculate the age gap after prediction. The prediction API rejects this field. Examination dates are used separately for longitudinal analyses.

## Run the research code

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m smac.train --help
python -m smac.longitudinal --help
python -m smac.associations --help
```

| Task | Implementation |
| --- | --- |
| Check input definitions, units and system assignment | [Web field dictionary](smac/web/inputs.py) and [candidate variables](smac/prepare.py) |
| Prepare a local study and fit the reference model | [Pipeline guide](smac/PIPELINE.md) and [training](smac/train.py) |
| Inspect text fusion, network layers and the loss | [Model card](MODEL_CARD.md) and [PyTorch model](smac/model.py) |
| Estimate age at one examination | [Inference](smac/inference.py) and [local web application](smac/web/server.py) |
| Estimate longitudinal slopes and training-derived groups | [Longitudinal analysis](smac/longitudinal.py) |
| Analyse system-specific associations with recorded disease | [Association analysis](smac/associations.py) |

## Enable local predictions

Use compatible checkpoints trained on the same measurement dictionary. Set either or both environment variables before starting the server.

```sh
export SMAC_FULL_CHECKPOINT="$HOME/private/full_20260914.pt"
export SMAC_NO_TEXT_CHECKPOINT="$HOME/private/no_text_20260914.pt"
python -m smac.web.server
```

The full model accepts a 2,560-dimensional report vector. The separate no-text model accepts measurements without a report. To encode a de-identified document offline in the prototype, optionally install `transformers==4.51.3 safetensors==0.8.0 accelerate==1.8.1` and set `SMAC_QWEN_DIR` to a trusted local Qwen3-Embedding-4B directory. Details and limitations are in the [model card](MODEL_CARD.md).

## Scope and privacy

This source release contains no study records, report text, stored embeddings, participant-level predictions, fitted preprocessing statistics or trained weights. The tests generate artificial inputs locally. The analysis starts from locally supplied examination tables and aligned embeddings. Reproducing cohort estimates requires authorised access to those inputs.

Keep all inputs, fitted checkpoints and derived files outside the repository. Run the prototype on your own computer and use only de-identified inputs. Do not submit records through issues or pull requests. This software is for research only.
