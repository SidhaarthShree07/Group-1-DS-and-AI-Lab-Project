# Model card: ContextGuard cell-repair model

Author: Sidhaarth Shree. Every number below is taken from the Milestone 4 and 5 reports and `docs/tables/`.

## Model

| | |
|---|---|
| Base model | Gemma 4 E4B-it (Apache-2.0; 7.9 B parameters loaded, 4.5 B effective) |
| Fine-tuning | LoRA, rank 16, alpha 32, dropout 0.05, on the attention and MLP projections (34.9 M trainable parameters, 0.44%); adapters merged into the weights, bfloat16 |
| Final weights | Equal average of three fine-tuned versions: the M4 model, retrain A and retrain B (`scripts/blend_models.py`); published at [Hugging Face](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) |
| Input | One prompt per candidate cell, built from the dirty table only: the row with the cell marked, a profile of the column, dependency evidence and similar rows (`src/profiling/context.py`) |
| Output | JSON `{"is_error", "error_type", "evidence", "repair"}`, plus P(error) read from the first answer token and the minimum token probability of the repair value |
| Decoding | Greedy, so a run repeats exactly |
| Resources | Peak GPU memory 16.8 GiB; 0.231 s per model call (merged weights) |

The model is one stage of a pipeline. Detectors choose which cells it sees, a gate decides what its answer is allowed to do (flag at P(error) 0.5, repair at 0.8 with the repair value's weakest token at least 0.9), and a rule-based validator labels each repair *verified*, *not verified* or *needs review*. It is not meant to be run on every cell of a table without that pipeline.

## Training data

- **M4 model:** one epoch on 55,091 instruction examples built from five benchmark tables (Hospital, Flights, Beers, Rayyan, Movies), external tables (Tax, Inpatient, Facilities) and synthetic errors (20% of the training set), with entity-aware 70 / 15 / 15 splits and 29 leakage checks (M2).
- **Retrain A:** two epochs, adding four error families injected only into the clean training splits: realistic typos, abbreviations and initials, scrambled categorical values, and high-rate empty cells in repeating columns.
- **Retrain B:** as A, plus the blank-context lines for empty cells. The training mix has 20,722 examples: newly generated examples, a replay of the M4 examples, and 1,040 examples of cells that are genuinely empty.
- No validation, test or unseen table was used for training. All model choices were made on the validation splits of the five core tables.

## Evaluation

| Setting | Result |
|---|---|
| Validation, five core tables (29,200 cells) | F1 0.932, precision 0.950, ECE 0.014, 129 false flags, 327 wrong repairs at the gate |
| Unseen tables, final pipeline | mean F1 0.507 (Raha and Baran with 20 labelled rows 0.454, dBoost 0.262, HoloClean 0.229) |
| Unseen tables, per table | Soccer 0.807, German 0.780, Billionaire 0.766, Marketing 0.177, Restaurant 0.006 |
| Repairs applied without a human, unseen tables | wrong 1.5% (German) to 13.4% (Marketing); 98.3% on Restaurant |
| Core test splits (M4 model) | mean F1 0.741; applied repairs 975 right, 13 wrong |

## Intended use

Finding and repairing cell-level errors in tabular data (typos, wrong formats, rule breaks, empty values that should be filled) where a person reviews the result. Safe mode, where nothing is applied until a person accepts it, is the default in the app.

## Where it should not be relied on

- **Tables with very few errors.** On Restaurant (0.5% of cells wrong) false flags outnumber the errors and almost every applied repair is wrong.
- **Errors that look valid on their own,** such as a real category value in the wrong row: the detectors do not send them to the model (Marketing recall 0.097).
- **Empty cells under another labelling policy.** Whether an empty cell is an error depends on how a table was labelled; the model may flag blanks that a table treats as normal.
- **Values with no reference.** Where no rule or other row gives the right value, a repair is a guess; such repairs are *not verified* or left for review.
- **High-stakes decisions without review.** A *verified* repair is consistent with the rules, not proven correct.

## Licences

Code: Apache-2.0. Base model: Gemma 4 E4B-it, Apache-2.0. The fine-tuned weights are not stored in this repository; they are published on Hugging Face (https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) under CC BY-NC 4.0 (free to use, share and adapt with credit, not for commercial use), with Google's original model staying under Apache-2.0. Training data sources and their licences are listed in `THIRD_PARTY.md` and `data/README.md`.
