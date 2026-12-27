# Compute budget

Caps come from Section 17 of [ROADMAP.md](../ROADMAP.md) for the 14-day plan. A cap is a limit, not a prediction. Fill the measured columns from run records only, and leave them empty until then.

## TPU hours

| Phase | Cap | Measured | Run records |
|---|---|---|---|
| 1. Smoke test | 1 | | |
| 4. Pilots | 3 | | |
| 5. Pretraining | 9 | | |
| 5. Three starting points | 3 | | |
| 6. Hard negatives and control | 5 | | |
| 7. Teacher embeddings and alignment | 10 | | |
| 8. Adaptation | 3 | | |
| 9. Missing ablations | 1 | | |
| Reserve | 5 | | |
| **Total** | **40** | | |

Weekly limit: 20 hours. Session limit: 9 hours. Source: [Kaggle's TPU documentation](https://www.kaggle.com/docs/tpu).

## Other compute

| Job | Estimate | Measured |
|---|---|---|
| Checking the evaluation code, Phase 2 | About 3 GPU hours | |
| Baselines on dev sets, Phase 4 | About 8 GPU hours | |
| Baselines on sealed sets, Phase 11 | About 10 GPU hours | |
| Preparing data on Kaggle CPUs | 2 to 3 sessions | |

## Session facts to measure in Phase 1

| Fact | Planning value | Measured |
|---|---|---|
| Accelerator | TPU v5e-8, eight chips, 16 GB each | |
| Weekly quota shown in your account | 20 hours | |
| Host memory | Unknown | |
| CPU count | Unknown | |
| Free disk | Unknown | |
| Python, JAX and Flax | 3.12, 0.7.2 and 0.12 | |
| Queue wait | 10 to 13 hours in one user's report | |
| Private dataset limit | Unknown | |

## Speed to measure in Phases 4 and 5

| Job | Share of peak speed needed | Measured share |
|---|---|---|
| Pretraining on 5 billion tokens | 0.8% | |
| One contrastive run, 10 passes | 2.0% | |
| Teacher embeddings for 6 million texts | 1.5% | |
| Alignment, 10 passes | 1.8% | |
| Alignment, 30 passes | 5.3% | |
| Encoding all MS MARCO passages | 1.9% | |

## Storage

| Where | Estimate | Measured |
|---|---|---|
| Private Kaggle datasets | 16.9 GB | |
| Private Hugging Face repository | Under 20 GB | |
| Laptop | Under 10 GB of 59 GB free | |
