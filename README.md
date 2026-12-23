# S-MAC

The **System-guided Multimodal Ageing Clock (S-MAC)** estimates whole-body and seven system-specific model ages from a single health examination. Across repeated examinations, the slope of each model age over time estimates ageing pace.

[Model details](MODEL_CARD.md) · [Web interface](#web-interface) · [Training and analysis](smac/PIPELINE.md) · [Source code](smac/)

## Model architecture

![Seven system encoders combine 70 clinical measurements with report embeddings. Solid arrows show prediction and dashed arrows show age supervision during training.](docs/images/smac-architecture.png)

The model uses 70 clinical measurements, their observation masks, sex information and a shared examination report embedding. **Chronological age at the first valid examination is the training target** for all eight prediction heads. The structured predictors exclude chronological age.

## Web interface

![The English preview shows the body function fields on the left and eight model age outputs on the right. Optional chronological age appears separately in the comparison panel.](docs/images/smac-interface.png)

The [single-examination interface](smac/web/) runs locally in English and Chinese. The optional **chronological age** field is used only in the browser to calculate the age gap after prediction. The prediction API rejects this field.

### Run the preview

From the root of this repository, use Python 3.12 in a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install Flask==3.0.3
python -m smac.web.server
```

Open [the local interface](http://127.0.0.1:8766/) and use the system menu to browse the 70 fields. The blank preview shown above requires no data or weights. To run predictions, [configure a local checkpoint](#enable-local-predictions).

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

## Version note

This seven-system implementation supersedes the earlier GRU prototype. The eighth output is whole-body model age. There is no additional “General” system. Earlier GRU checkpoints are incompatible with S-MAC.
