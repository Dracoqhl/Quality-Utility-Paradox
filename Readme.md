# The Quality-Utility Paradox

This repository provides the source code, data, prompts, and training configurations for the paper "The Quality-Utility Paradox: Why High-Reward Data Impairs Small Model Mathematical Reasoning".

The repository is organized around the main components needed to reproduce and extend the experiments: released training datasets, DFT training scripts, reward scoring utilities, evaluation references, and data construction prompts.

## 1. Released Data (`dataset/`)

The released datasets are provided in `.parquet` format. The directory contains four datasets:

* `dataset/NuminaMath Subset.parquet`: The original NuminaMath subset used as the source problem set.
* `dataset/SLM-RFT.parquet`: The problem set constructed from SLM-RFT responses.
* `dataset/Oracle-Refined.parquet`: The oracle-refined version of the SLM-RFT data.
* `dataset/Oracle-Synthesized.parquet`: The oracle-synthesized data.

Each file follows the training schema used by the DFT pipeline, with prompts and responses stored under the `prompt`, `reward_model`, and `extra_info` fields. The parquet format is used to keep the repository compact while preserving the training-ready schema.

## 2. Training Code

Our training pipeline is built upon the open-source **DFT** framework.

* **Base Repository:** [https://github.com/yongliang-wu/DFT](https://github.com/yongliang-wu/DFT)
* **Environment Setup:** Please refer to the `README.md` in the base repository for installation instructions.

### Provided Training Scripts (`scripts/`)
We provide the training scripts and configurations used in our experiments:

* `scripts/run_1.5b.sh`: Configuration for the 1.5B model.
* `scripts/run_7b.sh`: Configuration for the 7B model.

The scripts are intended as reproducibility templates for the released codebase. Please adjust local data paths, validation paths, checkpoint paths, and logging options according to the installed DFT environment.

> **⚠️ Note on 7B Model Training:**
> Due to VRAM constraints, we set `data.micro_batch_size_per_gpu=2` for the 7B model experiments. This configuration is explicitly reflected in `scripts/run_7b.sh`.

## 3. Evaluation Code

### Downstream Utility
Our evaluation protocol follows the standard benchmarks provided by the **Qwen2.5-Math** repository.
* **Base Repository:** [https://github.com/QwenLM/Qwen2.5-Math/tree/main](https://github.com/QwenLM/Qwen2.5-Math/tree/main)

### Perceived Quality (Reward Scoring)
To reproduce the perceived quality analysis presented in the paper, we provide the scoring script used to evaluate data samples:

* `scripts/reward_scoring.py`: The script utilizes the **Qwen2.5-72B-reward** model to compute reward scores for the generated reasoning paths.

The reward scoring script expects a JSON input file with `problem` and `solution` fields. The released datasets are stored in `.parquet` format to reduce repository size, so users who want to run reward scoring should first convert the relevant parquet fields into this JSON format.

## 4. Data Construction Prompts (`prompts/`)

We provide the exact system prompts used for our data synthesis pipeline:

* `prompts/filters.txt`: The prompt used for the initial conservative filtering of the SLM-RFT data.
* `prompts/refinement.txt`: The prompt used for standard Oracle Refinement.
* `prompts/style_aligned_refinement.txt`: The prompt used for our proposed Style-Aligned Refinement.

## 5. License

This repository is released under the MIT License. See `LICENSE` for details.
