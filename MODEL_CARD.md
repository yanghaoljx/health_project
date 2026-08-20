# Model card

## Summary

The model is a gated recurrent unit that integrates repeated structured examination variables with fixed-dimensional report representations. It produces visit-level multisystem latent states, which are subsequently calibrated to model age. Longitudinal change in the model-age gap is used to estimate ageing velocity.

## Included artifacts

- Multimodal final state dictionary and required JSON configuration.
- Numeric-only final state dictionary for ablation and external validation.

## Excluded artifacts

Participant-level records, identifiers, free-text reports, report embeddings, preprocessing source data, optimization checkpoints and study results are not distributed.

## Limitations

The weights were developed from a single-centre health-examination cohort. Transportability depends on population, measurement procedures, feature mapping and missingness. Outputs require independent validation and are not suitable for clinical diagnosis or treatment.
