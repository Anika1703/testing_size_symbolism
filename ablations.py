"""
Run phoneme ablations for the size-symbolism classifiers.

The script trains logistic-regression and decision-tree classifiers for each
target language and genealogical-similarity bin, then evaluates six conditions:

  1. Baseline (all phonemes)
  2. Scrambled labels
  3. No vowels
  4. High-frequency phonemes
  5. Only plosives
  6. Only nasals

Run from the repository root:

    python ablation_classifiers.py

Outputs are written to ./ablation_results/:
  - ablation_results_by_language.csv
  - ablation_summary.csv
"""

import os

import numpy as np
import pandas as pd
from ipatok import tokenise
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IPATOK_CONFIG = {
    "strict": False,
    "replace": True,
    "diphthongs": True,
    "tones": True,
    "unknown": False,
}

BIN_ORDER = ["Most Similar", "Somewhat Similar", "Least Similar"]
OUTPUT_DIR = "./ablation_results"

# The scrambled-label control is stochastic by default, matching the original
# experiment. Set this to an integer (e.g., 42) for a deterministic rerun.
SCRAMBLE_SEED = None

DT_MAX_DEPTHS = [3, 4, 5, 6]
DT_MIN_SAMPLES_SPLIT = [2, 3, 5, 7, 10]
DT_RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Phoneme inventories
# ---------------------------------------------------------------------------

# Vowels removed in the "No Vowels" condition.
VOWEL_PHONES = {
    "i", "y", "ɨ", "ʉ", "ɯ", "u", "ɪ", "ʏ", "ʊ",
    "e", "ø", "ə", "ɵ", "ɤ", "o",
    "ɛ", "œ", "ɜ", "ʚ", "ʌ", "ɔ", "æ", "a", "ɶ", "ɑ", "ɒ",
}

# 23 cross-linguistically common phonemes used in the final
# high-frequency-phoneme condition.
HIGH_FREQUENCY_PHONES = {
    "p", "t", "k", "g", "ʔ", "b", "d", "m",
    "n", "ŋ", "f", "v", "s", "z", "h", "j", "l",
    "w", "i", "e", "o", "a", "u",
}

PLOSIVES = {
    "p", "b", "t", "d", "ʈ", "ɖ", "c", "ɟ",
    "k", "g", "q", "ɢ", "ʔ",
}

NASALS = {
    "m", "ɱ", "n", "n̪", "ɳ", "ɲ", "ŋ", "ɴ",
}


CONDITIONS = [
    "Baseline",
    "Scrambled Labels",
    "No Vowels",
    "High-Frequency Phonemes",
    "Only Plosives",
    "Only Nasals",
]


# ---------------------------------------------------------------------------
# IPA extraction and tokenization
# ---------------------------------------------------------------------------

def extract_lines_from_pdf(pdf_path):
    """Extract the first 30 non-empty lines from a language PDF."""
    lines = []

    try:
        for page_layout in extract_pages(pdf_path):
            for element in page_layout:
                if isinstance(element, LTTextContainer):
                    for text_line in element:
                        line = text_line.get_text().strip()
                        if line and not line.isspace():
                            lines.append(line)
    except Exception as exc:
        print(f"ERROR reading {pdf_path}: {exc}")
        return None

    return lines[:30]


def combine_affricates(tokens):
    """Combine affricate sequences using the same rules as the baseline."""
    tie_bars = ["\u0361", "\u035C"]
    affricate_pairs = {
        ("t", "s"), ("t", "ʃ"), ("t", "ɕ"), ("t", "ʂ"),
        ("d", "z"), ("d", "ʒ"), ("d", "ʑ"), ("d", "ʐ"),
        ("ʈ", "ʂ"), ("ɖ", "ʐ"),
        ("t", "θ"), ("d", "ð"),
    }

    combined = []
    i = 0

    while i < len(tokens):
        if i == len(tokens) - 1:
            combined.append(tokens[i])
            break

        current = tokens[i]
        next_token = tokens[i + 1]

        if any(tb in next_token for tb in tie_bars):
            combined.append(current + next_token)
            i += 2
            continue

        if any(current.endswith(tb) for tb in tie_bars):
            combined.append(current + next_token)
            i += 2
            continue

        current_clean = "".join(
            c for c in current if c.isalpha() or c in "ʃʒɕʑʂʐθð"
        )
        next_clean = "".join(
            c for c in next_token if c.isalpha() or c in "ʃʒɕʑʂʐθð"
        )

        if (current_clean, next_clean) in affricate_pairs:
            combined.append(current + "\u0361" + next_token)
            i += 2
            continue

        combined.append(current)
        i += 1

    return combined


def tokenize_with_ipatok(text):
    """Tokenize IPA text and combine affricates."""
    try:
        tokens = tokenise(
            text,
            strict=IPATOK_CONFIG["strict"],
            replace=IPATOK_CONFIG["replace"],
            diphthongs=IPATOK_CONFIG["diphthongs"],
            tones=IPATOK_CONFIG["tones"],
            unknown=IPATOK_CONFIG["unknown"],
        )
        return combine_affricates(tokens)
    except Exception as exc:
        print(f"WARNING: tokenization failed for {text!r}: {exc}")
        return []


def analyzer_for(condition):
    """Return the CountVectorizer analyzer for one ablation condition."""

    def analyzer(doc):
        tokens = tokenize_with_ipatok(doc)

        if condition in {"Baseline", "Scrambled Labels"}:
            return tokens
        if condition == "No Vowels":
            return [token for token in tokens if token not in VOWEL_PHONES]
        if condition == "High-Frequency Phonemes":
            return [token for token in tokens if token in HIGH_FREQUENCY_PHONES]
        if condition == "Only Plosives":
            return [token for token in tokens if token in PLOSIVES]
        if condition == "Only Nasals":
            return [token for token in tokens if token in NASALS]

        raise ValueError(f"Unknown condition: {condition}")

    return analyzer


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def get_bin_languages(target_language, bin_df, similarity_bin):
    """Return the comparison languages in one similarity bin."""
    return bin_df[
        (bin_df["Target_Language"] == target_language)
        & (bin_df["Similarity_Bin"] == similarity_bin)
    ]["Comparison_Language"].tolist()


def process_language_data(language, ipa_folder="IPA"):
    """Load the 30 IPA words and their binary size labels for one language."""
    pdf_path = os.path.join(ipa_folder, f"{language.upper()}.pdf")

    if not os.path.exists(pdf_path):
        print(f"ERROR: file not found: {pdf_path}")
        return None, None

    lines = extract_lines_from_pdf(pdf_path)
    if not lines:
        return None, None

    if len(lines) != 30:
        print(f"WARNING: {language} produced {len(lines)} lines; expected 30")

    labels = [0] * 15 + [1] * 15
    return lines, labels


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def fit_models(train_data, train_labels, test_data, analyzer):
    """Fit LR and all candidate decision trees for one condition."""
    vectorizer = CountVectorizer(
        analyzer=analyzer,
        lowercase=False,
        token_pattern=None,
    )

    try:
        vectorizer.fit(train_data)
    except ValueError:
        return None

    x_train = vectorizer.transform(train_data).toarray()
    x_test = vectorizer.transform(test_data).toarray()

    if x_train.shape[1] == 0:
        return None

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(x_train, train_labels)
    lr_predictions = lr_model.predict(x_test)

    dt_candidates = []

    for max_depth in DT_MAX_DEPTHS:
        for min_samples_split in DT_MIN_SAMPLES_SPLIT:
            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=DT_RANDOM_STATE,
            )
            model.fit(x_train, train_labels)

            dt_candidates.append({
                "prediction": model.predict(x_test),
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
            })

    return lr_predictions, dt_candidates


def evaluate_condition(
    condition,
    train_data,
    train_labels,
    test_data,
    test_labels,
    scramble_rng,
):
    """Train and evaluate one ablation condition."""
    fitted = fit_models(
        train_data,
        train_labels,
        test_data,
        analyzer_for(condition),
    )

    if fitted is None:
        return np.nan, np.nan, np.nan, np.nan

    lr_predictions, dt_candidates = fitted

    # Choose the DT hyperparameters on target-test accuracy, matching the
    # baseline experiment.
    best_dt = max(
        dt_candidates,
        key=lambda candidate: accuracy_score(
            test_labels,
            candidate["prediction"],
        ),
    )

    if condition == "Scrambled Labels":
        eval_labels = scramble_rng.permutation(test_labels)
    else:
        eval_labels = test_labels

    lr_accuracy = accuracy_score(eval_labels, lr_predictions)
    dt_accuracy = accuracy_score(eval_labels, best_dt["prediction"])

    return (
        lr_accuracy,
        dt_accuracy,
        best_dt["max_depth"],
        best_dt["min_samples_split"],
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def summarize_results(results_df):
    """Create a Table-2-style summary of mean accuracy by condition and bin."""
    suffix_by_bin = {
        "Most Similar": "Most",
        "Somewhat Similar": "Somewhat",
        "Least Similar": "Least",
    }

    rows = []

    for condition in CONDITIONS:
        condition_df = results_df[results_df["Condition"] == condition]
        row = {"Condition": condition}

        for bin_name, suffix in suffix_by_bin.items():
            bin_df = condition_df[
                condition_df["Similarity_Bin"] == bin_name
            ]
            row[f"LR_{suffix}"] = 100 * bin_df["LR_Accuracy"].mean()
            row[f"DT_{suffix}"] = 100 * bin_df["DT_Accuracy"].mean()

        row["LR_Mean"] = np.mean([
            row["LR_Most"],
            row["LR_Somewhat"],
            row["LR_Least"],
        ])
        row["DT_Mean"] = np.mean([
            row["DT_Most"],
            row["DT_Somewhat"],
            row["DT_Least"],
        ])

        rows.append(row)

    summary = pd.DataFrame(rows)

    numeric_columns = [
        column for column in summary.columns
        if column != "Condition"
    ]
    summary[numeric_columns] = summary[numeric_columns].round(2)

    return summary


def print_summary(summary):
    """Print the final ablation table."""
    columns = [
        "Condition",
        "LR_Mean",
        "DT_Mean",
        "LR_Most",
        "LR_Somewhat",
        "LR_Least",
        "DT_Most",
        "DT_Somewhat",
        "DT_Least",
    ]

    print("\n" + "=" * 100)
    print("FINAL ABLATION RESULTS (%)")
    print("=" * 100)
    print(summary[columns].to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    bin_df = pd.read_csv("./Data/language_bins_lookup.csv")
    target_languages = list(bin_df["Target_Language"].unique())

    scramble_rng = np.random.default_rng(SCRAMBLE_SEED)

    print("=" * 72)
    print("Running phoneme ablations")
    print(f"Target languages: {len(target_languages)}")
    print(f"Conditions: {', '.join(CONDITIONS)}")
    print("=" * 72)

    results = []

    for target_index, target_language in enumerate(target_languages, start=1):
        print(
            f"\n[{target_index}/{len(target_languages)}] "
            f"Target: {target_language}"
        )

        target_data, target_labels = process_language_data(target_language)
        if target_data is None:
            print("  Skipping target: data unavailable")
            continue

        for similarity_bin in BIN_ORDER:
            bin_languages = get_bin_languages(
                target_language,
                bin_df,
                similarity_bin,
            )

            train_data = []
            train_labels = []

            for language in bin_languages:
                language_data, language_labels = process_language_data(language)

                if language_data is not None:
                    train_data.extend(language_data)
                    train_labels.extend(language_labels)

            if not train_data:
                print(f"  {similarity_bin}: no training data")
                continue

            print(f"  {similarity_bin}")

            for condition in CONDITIONS:
                print(f"    Running {condition} ... ", end="", flush=True)

                lr_accuracy, dt_accuracy, best_depth, best_split = (
                    evaluate_condition(
                        condition=condition,
                        train_data=train_data,
                        train_labels=train_labels,
                        test_data=target_data,
                        test_labels=target_labels,
                        scramble_rng=scramble_rng,
                    )
                )

                results.append({
                    "Condition": condition,
                    "Target_Language": target_language,
                    "Similarity_Bin": similarity_bin,
                    "LR_Accuracy": lr_accuracy,
                    "DT_Accuracy": dt_accuracy,
                    "DT_Best_Max_Depth": best_depth,
                    "DT_Best_Min_Samples_Split": best_split,
                    "Num_Training_Languages": len(bin_languages),
                })

                print(
                    f"done "
                    f"(LR={100 * lr_accuracy:.1f}%, "
                    f"DT={100 * dt_accuracy:.1f}%)"
                )

    results_df = pd.DataFrame(results)
    summary = summarize_results(results_df)

    detailed_path = os.path.join(
        OUTPUT_DIR,
        "ablation_results_by_language.csv",
    )
    summary_path = os.path.join(
        OUTPUT_DIR,
        "ablation_summary.csv",
    )

    results_df.to_csv(detailed_path, index=False)
    summary.to_csv(summary_path, index=False)

    print_summary(summary)

    print("\nSaved:")
    print(f"  {detailed_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()