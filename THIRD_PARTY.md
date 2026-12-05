# Third-party data, models and tools

| Resource | Used for | Licence | Notes |
|---|---|---|---|
| Raha benchmark tables (Hospital, Flights, Beers, Rayyan, Movies, Tax) — github.com/BigDaMa/raha | Training and evaluation | Apache-2.0 | Canonical copies of the five core tables; Tax (20,000-row sample) |
| TableEG release (annotations, Restaurant, Marketing, Credit, Soccer test files) — github.com/viviancircle/TableEG | Error-type labels, unseen-table tests, downstream test | Artifacts released without a separate licence file; model outputs fall under the Llama 3.1 Community Licence | Team licence review 28 Oct 2026: approved for research use and sharing with attribution. Raw files are not stored in this repository; "Built with Llama" attribution applies to TableEG outputs. TableEG's training files are not used |
| Kaggle "Give Me Some Credit" (via TableEG) | Downstream experiment (RQ4) | Kaggle competition rules | Not redistributed |
| Clean Me If You Can (Ahmadi et al., PVLDB 2026) — github.com/D2IP-TUB/Clean-Me-If-You-Can, data at zenodo.org/records/20841898 (DOI 10.5281/zenodo.20841898) | Real-error address test slice (Germany) | Ground truth derived from OpenStreetMap: ODbL 1.0; Zenodo record lists CC BY 4.0; code MIT | Share-alike and OpenStreetMap attribution: any file derived from the Germany slice stays under ODbL 1.0, credits OpenStreetMap contributors, and is published separately from the training files (test-only) |
| Gemma 4 E4B-it — huggingface.co/google/gemma-4-E4B-it | Base model | Apache-2.0 | Fine-tuned with LoRA |
| Qwen3-4B-Instruct-2507, Qwen3.5-9B — huggingface.co/Qwen | Zero-shot baselines in the model comparison | Apache-2.0 | Not part of the final system |
| BClean repository (Inpatient, Facilities) — github.com/thethe-github/BClean (the paper's own repository; a second copy of the data is at github.com/yyssl88/BClean) | Training only | No licence file; terms inherited from the benchmarks it bundles | Team licence review 28 Oct 2026: approved for research use and sharing with attribution; prepared training files are shared as a release asset, raw files are not stored here |
| ZeroED repository (Billionaire) — github.com/ZJU-DataVIP-Lab/ZeroED | Unseen-table test | No licence file; terms inherited from the benchmarks it bundles | Team licence review 28 Oct 2026: approved for research use and sharing with attribution; test-only table, not part of the training files |
| UCI Adult (Becker and Kohavi, 1996, doi 10.24432/C5XW20), Bike Sharing (Fanaee-T, 2013, doi 10.24432/C5W894), Wine Quality (Cortez et al., 2009, doi 10.24432/C56S3T) | Clean tables for training-only synthetic augmentation | CC BY 4.0 | Keep attribution; `adult.test` stays held out |

## Web Demo Tables (`app/web/public/demo/`)

Three compact demo tables (~195–203 rows each) are tracked in `app/web/public/demo/` so the deployed web app can run live cleaning demos without distributing full raw datasets. All three tables contain public figures' names, no private data (zero emails, phone numbers, SSNs, or private residential addresses).

| Demo File | Source Dataset & Origin | Rows × Cols | Real Error Cells | Rule File | Licence | Privacy Audit |
|---|---|---:|---:|---|---|---|
| `beers_demo.csv` | Raha Craft Beers (`github.com/BigDaMa/raha`, `datasets/beers/dirty.csv`) | 199 × 10 | 386 (19.40%) | `beers.yaml` (6 columns, 2 relations) | Apache-2.0 | Public brewery & product data only; no private data |
| `soccer_demo.csv` | TableEG Soccer (`github.com/viviancircle/TableEG`, unseen benchmark) | 203 × 10 | 154 (7.59%) | None (unseen) | Generated with Llama 3.1, see its licence (team licence review 28 Oct 2026) | Public club/stadium/season figures; no private data |
| `billionaire_demo.csv` | ZeroED Billionaire (`github.com/ZJU-DataVIP-Lab/ZeroED`, unseen benchmark) | 195 × 22 | 560 (13.05%) | None (unseen) | Benchmark release (team licence review 28 Oct 2026) | Public figures' names, no private data |
