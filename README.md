# What Survives Genealogy? Stress-Testing Size Sound Symbolism Across 27 Languages
 
This repository contains the data, model checkpoint, and code for the baseline and adversarial experiments reported in the paper.
 
## Data
 
**`Data/corpus_combined_new.csv`** — 810 size adjectives across 27 languages.
 
| Column | Description |
| --- | --- |
| `transcription` | IPA transcription |
| `label` | `0` = small, `1` = large |
| `lang_name` | Language |
 
**`Data/language_bins_lookup.csv`** — Target-relative similarity bins used for leave-one-language-out evaluation.
 
**`wikipron_combined.tsv`** — WikiPron IPA corpus used to pretrain the encoder.
 
**`IPA/`** — Source word lists. Machine-readable forms used in the experiments are in `corpus_combined_new.csv`.
 
## Baseline Classifiers
 
**`baseline_classifiers.py`** — Runs the bag-of-phoneme logistic regression and decision tree experiments, including leave-one-language-out evaluation across similarity bins.
 
```bash
python baseline_classifiers.py
```
 
## IPA Encoder
 
**`bert-ipa-model/`** — The pretrained IPA-BERT checkpoint and tokenizer used in the adversarial experiments.
 
The encoder has 2 BERT layers, hidden size 128, and 2 attention heads. It was pretrained with masked language modeling on approximately 1.6M WikiPron IPA entries. The encoder is frozen during downstream adversarial training.
 
**`tokenizer.py`** — Defines the custom `IpatokHFTokenizer` used by the adversarial scripts to load and tokenize inputs with the checkpoint.
 
## Similarity-Bin Adversarial Experiment
 
**`adversarial_scrubbing.py`** — Uses a frozen IPA-BERT encoder with a trainable projection, size classifier, and three-way similarity-bin classifier.
 
Multitask baseline:
 
```
use_adversarial = False
lambda = 0.0
```
 
Adversarial condition:
 
```
use_adversarial = True
lambda = 1.0
```
 
Use a separate `output_dir` for each condition, then run:
 
```bash
python adversarial_scrubbing.py
```
 
The script saves per-epoch metrics for each language and run. `all_results.csv` stores the final-epoch metrics. Results reported in the paper instead use the per-epoch files and the epoch-selection rule described in the paper. 
 
## Source-Language Adversarial Experiment
 
**`adversarial_scrubbing_languageid.py`** — Uses the same adversarial setup but predicts source-language identity rather than similarity bin. Gradient reversal is used to suppress source-language information while preserving size information.
 
The script also runs a post-hoc linear probe to measure how much source-language information remains recoverable.
 
```bash
python adversarial_scrubbing_languageid.py
```
 
## Indo-European Holdout
 
The repository also includes the Indo-European vs. non-Indo-European holdout analysis reported in the paper.