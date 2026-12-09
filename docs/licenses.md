# Licensing and dataset references

Milestone 6 documentation, part E. The full table of third-party resources, with notes, is in [`THIRD_PARTY.md`](../THIRD_PARTY.md); data audit details are in [`data/README.md`](../data/README.md) and the [data card](DATA_CARD.md). This page summarises what may be done with each part.

## Code

Apache-2.0 ([`LICENSE`](../LICENSE)). It covers everything under `src/`, `app/`, `scripts/`, `configs/` and `tests/`. Python and JavaScript dependencies keep their own licences (`requirements.txt`, `app/api/requirements.txt`, `app/web/package.json`).

## Model

| Part | Licence | Notes |
|---|---|---|
| Base model, Gemma 4 E4B-it | Apache-2.0 | Google. Fine-tuned with LoRA. |
| ContextGuard fine-tuned weights (`Shree-007/contextguard-gemma-4-e4b-blend` on Hugging Face) | CC BY-NC 4.0 | Free to use, share and adapt with credit; not for commercial use, including selling it as a service. This is not an OSI open-source licence. The Hugging Face repository carries the Apache-2.0 text and a NOTICE for the base model. |

The weights are not stored in this repository.

## Datasets

| Dataset | Used for | Licence or terms |
|---|---|---|
| Raha tables (Hospital, Flights, Beers, Rayyan, Movies, Tax) | Training and evaluation | Apache-2.0 |
| TableEG release (Restaurant, Marketing, Credit, Soccer; error-type labels) | Unseen-table tests, downstream test | No separate licence file; model outputs fall under the Llama 3.1 Community Licence. Team review: research use and sharing with attribution. Not redistributed. |
| Kaggle "Give Me Some Credit" (via TableEG) | Downstream experiment | Kaggle competition rules. Not redistributed. |
| Clean Me If You Can (Germany address slice) | Test-only | Ground truth derived from OpenStreetMap, ODbL 1.0 (share-alike, credit OpenStreetMap contributors); Zenodo record lists CC BY 4.0; code MIT. Files derived from it stay under ODbL 1.0. |
| BClean repository (Inpatient, Facilities) | Training only | No licence file; terms inherited from the benchmarks it bundles. Research use. |
| ZeroED repository (Billionaire) | Unseen-table test | No licence file; terms inherited from the benchmarks it bundles. Research use. |
| UCI Adult, Bike Sharing, Wine Quality | Clean tables for synthetic errors | CC BY 4.0 (keep attribution) |
| Demo tables in `app/web/public/demo/` (about 200 rows each, from Beers, Soccer and Billionaire) | The app's demo | Shared with attribution under the terms of their sources above; see `THIRD_PARTY.md`. |

Because several training sources have research-use terms only, the trained weights are released for non-commercial use.

## Models used for comparison only

Qwen3-4B-Instruct-2507 and Qwen3.5-9B (Apache-2.0) were used for the zero-shot comparison and a short pilot. They are not part of the final system.

## Citations

- Mahdavi et al. *Raha: A Configuration-Free Error Detection System.* SIGMOD 2019.
- Mahdavi and Abedjan. *Baran: Effective Error Correction via a Unified Context Representation and Transfer Learning.* PVLDB 13(11), 2020.
- Ni et al. *ZeroED: Hybrid Zero-shot Error Detection through Large Language Model Reasoning.* arXiv:2504.05345, 2025.
- Liu et al. *Towards Practical Benchmarking of Data Cleaning Techniques: On Generating Authentic Errors via Large Language Models (TableEG).* arXiv:2507.10934.
- Ahmadi et al. *Clean Me If You Can.* PVLDB 2026.
- Li et al. *CleanML: A Study for Evaluating the Impact of Data Cleaning on ML Classification Tasks.* ICDE 2021.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Gemma 4 E4B-it, Google DeepMind (huggingface.co/google/gemma-4-E4B-it).

Credit line for the weights: please credit Sidhaarth Shree and Google DeepMind when you use or adapt them.
