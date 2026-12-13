# Whose Emotion Do Text Classifiers Recover?

[![check](https://github.com/hacky1997/WhoseEmotionDoTextClassifiersRecover/actions/workflows/check.yml/badge.svg)](https://github.com/hacky1997/WhoseEmotionDoTextClassifiersRecover/actions/workflows/check.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License](https://img.shields.io/badge/license-Apache%202-blue?logo=apache&logoColor=white)](LICENSE)
[![Run outputs on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20run%20outputs-emotion__explicit__cue-yellow)](https://huggingface.co/datasets/hacky1997/emotion_explicit_cue)
![Paper status](https://img.shields.io/badge/paper-under%20review%20at%20IEEE%20TAC-lightgrey)

This repository contains the code and experiment setup for the paper *Whose Emotion Do Text Classifiers Recover? Explicit Cues, Reader-Inferred Emotion, and Cross-Corpus Transfer*. The paper is currently under review at *IEEE Transactions on Affective Computing*.

The project looks at a basic question: when a model reads a piece of text and assigns an emotion label, whose emotion is it identifying? Is it identifying what the writer says they felt, or the emotion that readers think the text expresses?

The distinction matters because emotion datasets do not all collect labels in the same way. Some use hashtags, some ask readers to interpret a text, and some record the writer's own reported emotion. This repository contains the code used to compare these kinds of labels and test how well emotion classifiers work across different datasets.

## What the study does

The experiments start by training five transformer-based text classifiers on tweets labelled with emotion hashtags. The models are then tested on four other emotion datasets. This is called **cross-corpus evaluation**: a model is trained on one dataset and tested on a different one.

The study also compares model predictions with human judgements on two datasets, crowd-enVENT and enISEAR. In these datasets, five readers were asked to infer the emotion expressed by each writer. The comparison includes:

- Classifiers trained on labels supplied by readers or writers.
- GPT-4o tested without task-specific training (zero-shot).
- Classifiers trained directly on each target dataset.

This makes it possible to examine whether a model's prediction agrees with the writer's reported emotion, with the emotion readers infer, or with neither.

## Main findings

The experiments produced four main findings:

- When the readers' most common choice did not match the writer's reported emotion, between **62.4% and 92.9%** of the classifier errors matched the readers' choice. When reader choices were shuffled, this figure was between **43.0% and 51.8%**.
- Most classifier errors still occurred on texts where readers did identify the writer's emotion correctly.
- All classifiers made use of explicit emotion words. Texts that expressed emotion without directly naming it were harder to classify on most target datasets, regardless of which dataset was used for training. Evidence of a shortcut tied specifically to the source dataset appeared only on MELD.
- Within the range tested in this study, neither a model's accuracy on its training dataset nor its confidence in its predictions indicated how well it would perform on other datasets.

Taken together, these results suggest that an evaluation based only on writer-reported labels may sometimes count a classifier's agreement with human readers as an error.

### A few terms used in this project

- **Writer-reported emotion:** the emotion the person who wrote the text says they felt.
- **Reader-inferred emotion:** the emotion another person thinks the text expresses.
- **Explicit emotion cue:** a word that names an emotion directly, such as "sad" or "angry". An implicit cue expresses an emotion without naming it directly.
- **Classifier:** a model that reads a text and assigns it an emotion label.
- **Cross-corpus transfer:** training a classifier on one dataset and testing it on a different dataset.
- **Zero-shot evaluation:** testing a model on a task without first training it specifically for that task.

## Pipeline overview

The diagram below shows the stages used to run the study.

![Emotion classification experiment pipeline](WhoseEmotion.png)

## Requirements

Before running the experiments, make sure you have:

- Python 3.10 or later.
- Access to an NVIDIA GPU. All reported experiments used a Tesla T4. The 1,740 training runs took about 157 GPU-hours in total.
- A Hugging Face account and an access token with permission to write to a dataset repository. Each run uploads its outputs to a dataset repository under this account.
- An OpenAI API key for the two stages that use GPT-4o. The `llm_transfer` stage makes about 8,900 API requests.

## Installation

Clone the repository and install its requirements:

```bash
git clone https://github.com/hacky1997/WhoseEmotionDoTextClassifiersRecover.git
cd WhoseEmotionDoTextClassifiersRecover
pip install -r requirements.txt
```

`requirements.txt` fixes the library versions used for the final experiment session. You can also install the repository as a package. This makes the `whose-emotion` command available:

```bash
pip install -e .
```

For stages that call generative models, install the additional dependencies:

```bash
pip install -e ".[llm]"
```

## Quick start

You can run a stage on your own computer or through Google Colab or Kaggle.

### Run on your own machine

1. Copy `.env.example` to `.env`.
2. Add the required secrets to `.env`.
3. Load those values into your shell:

   ```bash
   set -a; source .env; set +a
   ```

4. Run a stage. The example below runs the corpus audit:

   ```bash
   python run.py --stage audit --local
   ```

The `--local` option tells the program to read secrets from environment variables. By default, files created while a stage runs are stored in `./work`. Use `--work-dir` to choose a different folder.

### Run in Google Colab or Kaggle

1. Open `notebooks/run_stage.ipynb`.
2. Add `HF_TOKEN` and `HF_USERNAME` to the notebook platform's secret store. For the `llm` and `llm_transfer` stages, also add `OPENAI_API_KEY`.
3. Select a GPU runtime. In Kaggle, enable internet access as well.
4. Set the required `STAGE` value and run all notebook cells.

The notebook clones this repository and runs the selected stage. It reads the secrets from the platform's secret store.

### Resume a stage after an interruption

Run the same stage again. The pipeline skips runs that have already finished and continues interrupted runs from their last saved state.

## Reproducing the paper

To reproduce the results, run the core stages in the order shown in the [Stages](#stages) section. Run the `analysis` stage after the required experiment stages have finished.

The table below shows which stages are used for each part of the paper.

| Part of the paper | Stages required |
|---|---|
| Readers and classifier errors (Sections 6.1 and 6.2, Tables 2 and 3) | `cev_source`, `cev_target`, `cev_third`, `eni_source`, `eni_third`, `llm_transfer` |
| Cross-corpus transfer (Section 6.3, Table 4) | `main`, `target`, `intra`, `cev_third`, `llm_transfer` |
| Explicit cues and shortcut tests (Section 6.4, Table 5, Figure 2) | `audit`, `shortcut`, `cev_masked`, `target`, `cev_third`, `llm_transfer` |
| Prefix wording (Section 6.5) | `main`, `intra`, `prompt_map`, `prompt_map_full`, `placement`, `scaling` |
| Training setup (Supplementary Section S2) | `tuning`, `lr_sweep`, `convergence` |
| Other methods and generative models (Supplementary Section S4) | `llm`, `peft`, `rebalance` |

The `analysis` stage creates the paper's tables as LaTeX files and its figures as PNG files. It saves them in the `analysis/` folder of your Hugging Face dataset repository.

### Re-run the analysis using the published experiment outputs

The outputs from all reported runs are available in the public [emotion_explicit_cue dataset on Hugging Face](https://huggingface.co/datasets/hacky1997/emotion_explicit_cue).

The analysis code reads results from a dataset repository named `<HF_USERNAME>/emotion_explicit_cue`. You can therefore regenerate the tables and figures without training the models again:

1. Copy the released dataset into a dataset repository named `emotion_explicit_cue` under your own Hugging Face account. For example, clone the dataset with Git, change its remote to your repository, and push it there.
2. Set your own `HF_TOKEN` and `HF_USERNAME`, then run:

   ```bash
   python run.py --stage analysis --local
   ```

## Stages

The pipeline is divided into stages. The **core** stages produce the results discussed in the main paper. The **supplementary** stages produce additional checks and experiments reported in the supplement.

| Stage | Group | Training runs | What it does |
|---|---|---:|---|
| `audit` | core | none | Checks the datasets, including TF-IDF baselines, the *feel* probe, duplicate texts, and the share of explicit emotion items. |
| `tuning` | core | 240 | Selects the training setup for each encoder. |
| `main` | core | 350 | Runs the main experiment grid on SetFit/emotion and tests the models on four other datasets. |
| `intra` | core | 100 | Runs experiments on TweetEval and EmpatheticDialogues. |
| `target` | core | 150 | Trains reference models directly on GoEmotions, MELD, and ISEAR. |
| `shortcut` | core | 120 | Compares masking emotion cues with masking random words during training. |
| `cev_source`, `cev_masked`, `cev_target`, `cev_third` | core | 50, 20, 25, 25 | Runs the crowd-enVENT reader comparison, minimal-pair tests, and a control model trained on GoEmotions. |
| `eni_source`, `eni_third` | core | 50, 25 | Runs the reader comparison on enISEAR. |
| `llm_transfer` | core | none (API) | Tests GPT-4o without task-specific training on the transfer datasets, crowd-enVENT, and enISEAR. |
| `lr_sweep`, `convergence` | supplementary | 48, 80 | Checks convergence for DeBERTa-v3-base and ModernBERT-base. |
| `llm` | supplementary | none | Tests GPT-4o, Llama-3.1-8B-Instruct, and Ministral-8B-Instruct-2410 on the source test set. |
| `peft`, `rebalance`, `placement`, `scaling` | supplementary | 30, 20, 20, 27 | Tests parameter-efficient adaptation, class rebalancing, prefix placement, and larger training sets. |
| `prompt_map`, `prompt_map_full` | supplementary | 320, 40 | Tests few-shot data settings with classification and verbalizer heads. |
| `analysis` | | none | Combines the results, runs statistical tests, and creates the tables and figures. |

The `llm` stage also requires the Hugging Face account associated with `HF_TOKEN` to have accepted the licences for Llama-3.1-8B-Instruct and Ministral-8B-Instruct-2410. Supplementary Table S30 of the paper lists the runs included in each stage.

## Repository layout

```text
.
├── run.py                        Command-line entry point
├── src/whose_emotion/
│   ├── pipeline.py               Runs the steps in order for one stage
│   ├── cli.py                    Command-line options
│   └── steps/                    The pipeline, one file per step
├── notebooks/
│   ├── run_stage.ipynb           Runs one stage in Colab or Kaggle
│   └── archive/                  The original notebook that produced the paper
├── tools/export_notebook.py      Exports the notebook into steps/ and checks that they match
├── docs/CHANGES_FROM_NOTEBOOK.md The four changes made to the notebook code
├── requirements.txt              Library versions of the final experiment session
├── pyproject.toml                Package definition
└── .env.example                  Template for the secrets of a local run
```

## How the code is organized

The experiments were first developed and run in a single notebook. To make the work easier to run from the command line and in different environments, the notebook's code cells were moved into separate Python files under `src/whose_emotion/steps/`.

These files still run in notebook order and share variables with one another. `pipeline.py` runs them in the same shared namespace. This keeps the released code close to the original notebook that produced the paper's results.

| File | What it does |
|---|---|
| `step01_config.py` | Sets the study parameters and defines the run configurations for each stage. |
| `step02_environment.py` | Detects whether the code is running in Colab, Kaggle, or on a local machine. It loads secrets and selects the available device. |
| `step03_dependencies.py` | Checks the installed libraries and installs any that are missing. |
| `step04_storage.py` | Connects to the Hugging Face dataset repository used to store experiment outputs. |
| `step05_checkpoints.py` | Checks which runs are complete and which were interrupted, so the pipeline can resume work. |
| `step06_data.py` | Downloads each dataset, checks its checksum, and prepares the data splits. |
| `step07_models.py` | Creates the text encoders, classification heads, and optimizers. |
| `step08_training.py` | Trains the models for the selected stage. |
| `step08c_llm_transfer.py` | Runs zero-shot GPT-4o tests on the transfer datasets and reader-annotated datasets. |
| `step09_evaluation.py` | Calculates the evaluation metrics for each run. |
| `step09b_aggregation.py` | Combines the run results and performs the main statistical tests. |
| `step09c_robustness.py` | Runs the robustness checks. |
| `step09d_controls.py` | Runs control experiments without SetFit/emotion training. |
| `step09e_reader_perspective.py` | Runs the reader-related analyses on crowd-enVENT and enISEAR. |
| `step10_visualization.py` | Creates the figures. |
| `step11_finalize.py` | Uploads the final outputs and marks the session as complete. |

## Check the code against the original notebook

Run this command from the repository root:

```bash
python tools/export_notebook.py --check
```

The command exports the archived notebook again and checks that the generated step files match the files in `src/whose_emotion/steps/`.

There are four documented changes, listed in [docs/CHANGES_FROM_NOTEBOOK.md](docs/CHANGES_FROM_NOTEBOOK.md). They allow the code to run from the command line and outside Colab and Kaggle. None of these changes affects the calculations performed by an experiment. GitHub runs the same check after every push.

## Experiment outputs

Each run saves its settings, test logits, and evaluation metrics to the Hugging Face dataset repository `<HF_USERNAME>/emotion_explicit_cue`.

If that repository does not already exist, the code creates it as a private repository. The public [emotion_explicit_cue dataset](https://huggingface.co/datasets/hacky1997/emotion_explicit_cue) contains the released outputs. Its dataset card explains the folder structure and the format of the saved files.

## Datasets

The datasets are not stored in this GitHub repository. When a stage needs one, the code downloads it from its public source and checks the downloaded files against the SHA-256 values recorded in `shared/data_manifest.json`. The same checksums are listed in Supplementary Table S32 of the paper.

| Dataset | Reference |
|---|---|
| SetFit/emotion | Saravia et al. (2018) |
| GoEmotions | Demszky et al. (2020) |
| MELD | Poria et al. (2019) |
| ISEAR | Scherer and Wallbott (1994), Hugging Face copy `gsri-18/ISEAR-dataset-complete` |
| EmpatheticDialogues | Rashkin et al. (2019) |
| TweetEval emotion | Barbieri et al. (2020), based on Mohammad et al. (2018) |
| crowd-enVENT | Troiano, Oberländer, and Klinger (2023) |
| enISEAR | Troiano, Padó, and Klinger (2019) |

Each dataset has its own terms of use. Check those terms and follow the conditions set by the dataset creators before downloading or using the data.

## Citation

If you use this code or the released experiment outputs, please cite the paper:

> S. Naskar, "Whose Emotion Do Text Classifiers Recover? Explicit Cues, Reader-Inferred Emotion, and Cross-Corpus Transfer," manuscript under review at *IEEE Transactions on Affective Computing*, 2026.

```bibtex
@unpublished{naskar2026whoseemotion,
  author = {Naskar, Sayak},
  title  = {Whose Emotion Do Text Classifiers Recover? Explicit Cues, Reader-Inferred Emotion, and Cross-Corpus Transfer},
  note   = {Manuscript under review at IEEE Transactions on Affective Computing},
  year   = {2026},
  url    = {https://github.com/hacky1997/WhoseEmotionDoTextClassifiersRecover}
}
```

The citation will be updated with the journal volume, page numbers, and DOI if the paper is published. GitHub's **Cite this repository** option provides the same reference in other citation formats.
