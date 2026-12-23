# S-MAC model card

S-MAC is a research model for estimating model age from an examination. The eight outputs predict the same standardised chronological-age target during reference fitting. System outputs may share information through the common representation and examination text. They should not be interpreted as independent measurements of organ ageing.

## Inputs and system assignment

The [field definitions](smac/web/inputs.py) list original keys, English measurement names, units and assignments. A dagger (†) indicates a provisional unit. Confirm units against the source laboratory. The web interface does no unit conversion.

| System | Fields | Basis for grouping |
| --- | ---: | --- |
| Metabolic | 13 | Glucose regulation, lipid metabolism and thyroid function |
| Cardiovascular | 6 | Blood pressure, pulse and cardiovascular biomarkers |
| Kidney | 13 | Filtration markers and urinary findings |
| Liver | 12 | Liver enzymes, bilirubin and protein measures |
| Inflammation | 11 | White cell counts and differential |
| Haematology | 9 | Red cell and platelet measures |
| Body function | 6 | Anthropometric proxies including body size and fat distribution |

Assignments reflect the main clinical use of each measure. Each retained numerical field enters one system. Shared physiology remains possible. There is no separate general encoder. The clinical grouping is a modelling choice. The body-function measures do not assess physical performance directly.

For each examination the full model uses one aligned fixed vector from Qwen3-Embedding-4B. Numerical and text branches have different input contracts. Text is shared across systems through seven learned projections. There is no fixed allocation of a report category to a single system.

The research pipeline takes precomputed embeddings as input. It does not recreate the historical upstream text encoder. Document preparation, identifier removal, age cues, missing and duplicate reports, temporal eligibility and embedding alignment require independent verification before use. De-identify source documents and exclude information unavailable at prediction time. The optional web encoder processes one document with a local checkpoint. It rejects inputs over 4,096 characters or 1,024 tokens and normalises the final token representation. This describes the prototype only.

## Network

The [implementation](smac/model.py) uses a common width of 32 for numerical, text, shared and system-specific representations so that projections can be added or subtracted elementwise. This is a fixed design choice. Each MLP has two linear layers with GELU and 10% dropout between them.

| Block | Widths |
| --- | --- |
| Per-system numerical encoder, p measurements | 2p → 64 → 32 |
| Text projection | 2,560 → 128 → 32 |
| Shared encoder | 34 → 64 → 32 |
| Per-system age head | 64 → 32 → 1 |
| System aggregation score | 65 → 32 → 1 |
| Whole-body age head | 64 → 64 → 1 |

The numerical encoder receives the masked standardised measurements and their observation masks. Each fixed report vector is L2-normalised and multiplied by √2560 before the text projection. Let `e_k` be the encoded measurements of system `k` and `t` the projected text. A sigmoid gate modulates the projected report features element by element.

```text
h_k = e_k + sigmoid(G_k(concat(e_k, t))) ⊙ P_k(t)
z   = SharedMLP(concat(mean_k(h_k), sex, sex_observed))
s_k = GELU(Linear_k(LayerNorm(h_k − W z)))
a_k = fraction of originally observed measurements in system k
w_k = softmax_k(ScoreMLP(concat(z, s_k, a_k)))
age_global = BodyMLP(concat(z, sum_k(w_k s_k)))
age_k = SystemMLP_k(concat(Dropout(z, 0.25), s_k))
```

Each gate G maps 64 to 32 and each text projection P maps 32 to 32. The shared projection W is linear without bias. Each reconstruction decoder maps 32 to the number of fields in that system. Dropout is disabled during inference.

## Objective and selection

Training masks 10% of observed measurements at random and zeros the entire projected text representation with probability 0.10 per sample. The objective is

```text
Huber(whole body) + 0.30 × mean system Huber
                  + 0.05 × mean masked reconstruction MSE
                  + 0.01 × mean shared–specific decorrelation penalty
```

Both Huber terms use δ = 1. Each system reconstruction error is averaged over held-out observations, with zero contribution if none is held out. The decorrelation term averages squared entries of the batch cross-correlation matrix between shared and system-specific representations. Each of the last three terms averages equally over seven systems.

Training uses AdamW, a batch size of 256 and a gradient norm limit of 5. The learning-rate scheduler monitors validation mean absolute error with patience 4, reduction factor 0.5 and minimum rate 0.00001. See the [pipeline](smac/PIPELINE.md) for hyperparameter settings, checkpoint selection and random seeds.

## Availability

This release provides source code and architecture specifications. It excludes trained parameters and clinical inputs. Training on other cohorts may retain different columns and produce different estimates. The web interface checks the dictionary against the selected local checkpoint before enabling inference. Model age and its rate of change have no diagnostic interpretation in this application.
