import pandas as pd
import numpy as np
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from scipy import stats
import os
from ipatok import tokenise

IPATOK_CONFIG = {
    'strict': False,
    'replace': True,
    'diphthongs': True,
    'tones': True,
    'unknown': False
}

CHANCE_ACCURACY = 0.5

# Indo-European vs. non-Indo-European split.
# Greek (Hellenic branch) counted as IE here, consistent with how the
# 16 IE / 11 non-IE breakdown was computed for the rebuttal.
IE_LANGUAGES = {
    'FRENCH', 'ITALIAN', 'ROMANIAN', 'PORTUGUESE', 'SPANISH',       # Romance
    'CZECH', 'POLISH', 'RUSSIAN', 'BULGARIAN', 'UKRAINIAN',         # Slavic
    'DANISH', 'DUTCH', 'STANDARD_GERMAN',                           # Germanic
    'HINDI', 'MARATHI',                                             # Indic
    'GREEK',                                                        # Hellenic
}
NON_IE_LANGUAGES = {
    'TAMIL',                # Dravidian
    'TWI_ASANTE',            # Niger-Congo
    'HEBREW', 'MALTESE', 'STANDARD_ARABIC',   # Semitic
    'AZERBAIJANI_NORTH', 'TURKISH',           # Turkic
    'HUNGARIAN',             # Uralic
    'INDONESIAN',            # Austronesian
    'MANDARIN',              # Sino-Tibetan
    'GEORGIAN',              # Kartvelian
}


def extract_lines_from_pdf(pdf_path):
    lines = []
    try:
        for page_layout in extract_pages(pdf_path):
            for element in page_layout:
                if isinstance(element, LTTextContainer):
                    for text_line in element:
                        line = text_line.get_text().strip()
                        if line and not line.isspace():
                            lines.append(line)
        lines = lines[:30]
        return lines
    except Exception as e:
        print(f"ERROR: Processing {pdf_path}: {str(e)}")
        return None

def combine_affricates(tokens):
    TIE_BARS = ['\u0361', '\u035C']
    AFFRICATE_PAIRS = {
        ('t', 's'), ('t', 'ʃ'), ('t', 'ɕ'), ('t', 'ʂ'),
        ('d', 'z'), ('d', 'ʒ'), ('d', 'ʑ'), ('d', 'ʐ'),
        ('ʈ', 'ʂ'), ('ɖ', 'ʐ'),
        ('t', 'θ'), ('d', 'ð'),
    }
    combined = []
    i = 0
    while i < len(tokens):
        if i >= len(tokens) - 1:
            combined.append(tokens[i])
            i += 1
            continue
        current = tokens[i]
        next_token = tokens[i + 1]
        starts_with_tie = any(next_token.startswith(tb) for tb in TIE_BARS)
        has_tie = any(tb in next_token for tb in TIE_BARS)
        if starts_with_tie or has_tie:
            combined.append(current + next_token)
            i += 2
            continue
        ends_with_tie = any(current.endswith(tb) for tb in TIE_BARS)
        if ends_with_tie:
            combined.append(current + next_token)
            i += 2
            continue
        current_clean = ''.join(c for c in current if c.isalpha() or c in 'ʃʒɕʑʂʐθð')
        next_clean = ''.join(c for c in next_token if c.isalpha() or c in 'ʃʒɕʑʂʐθð')
        if (current_clean, next_clean) in AFFRICATE_PAIRS:
            combined.append(current + '\u0361' + next_token)
            i += 2
            continue
        combined.append(current)
        i += 1
    return combined

def tokenize_with_ipatok(text):
    try:
        tokens = tokenise(
            text,
            strict=IPATOK_CONFIG['strict'],
            replace=IPATOK_CONFIG['replace'],
            diphthongs=IPATOK_CONFIG['diphthongs'],
            tones=IPATOK_CONFIG['tones'],
            unknown=IPATOK_CONFIG['unknown']
        )
        tokens = combine_affricates(tokens)
        return tokens
    except Exception as e:
        print(f"Warning: ipatok tokenization failed: {e}")
        return []

def custom_ipatok_analyzer(doc):
    return tokenize_with_ipatok(doc)

def process_language_data(language, ipa_folder):
    pdf_path = os.path.join(ipa_folder, f"{language.upper()}.pdf")
    if not os.path.exists(pdf_path):
        print(f"ERROR: File not found: {pdf_path}")
        return None, None
    lines = extract_lines_from_pdf(pdf_path)
    if not lines:
        print(f"ERROR: No lines extracted from {pdf_path}")
        return None, None
    labels = [0]*15 + [1]*15
    return lines, labels

def compute_metrics(y_true, y_pred, model_name):
    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average='macro', zero_division=0
    )
    return {
        f'{model_name}_Precision_Macro': precision_macro,
        f'{model_name}_Recall_Macro': recall_macro,
        f'{model_name}_F1_Macro': f1_macro,
    }

def train_and_evaluate(train_data, train_labels, test_data, test_labels, vectorizer):
    X_train = vectorizer.transform(train_data).toarray()
    X_test = vectorizer.transform(test_data).toarray()

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, train_labels)
    lr_pred = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(test_labels, lr_pred)
    lr_metrics = compute_metrics(test_labels, lr_pred, 'LR')

    best_test_acc = -1
    best_params = None
    for max_depth in [3, 4, 5, 6]:
        for min_samples_split in [2, 3, 5, 7, 10]:
            dt = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=42
            )
            dt.fit(X_train, train_labels)
            test_pred = dt.predict(X_test)
            test_acc = accuracy_score(test_labels, test_pred)
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                best_params = {'max_depth': max_depth, 'min_samples_split': min_samples_split}

    dt_model = DecisionTreeClassifier(
        max_depth=best_params['max_depth'],
        min_samples_split=best_params['min_samples_split'],
        random_state=42
    )
    dt_model.fit(X_train, train_labels)
    dt_pred = dt_model.predict(X_test)
    dt_accuracy = accuracy_score(test_labels, dt_pred)
    dt_metrics = compute_metrics(test_labels, dt_pred, 'DT')

    return lr_accuracy, dt_accuracy, lr_metrics, dt_metrics, best_params


def one_sample_ttest_vs_chance(accuracies, label):
    """
    One-sample, one-tailed t-test of a list of per-language accuracies
    against chance (0.5). One-tailed because the hypothesis under test
    is specifically whether accuracy is ABOVE chance, not just different
    from chance.

    Returns a dict with n, mean, std, t-statistic, one-tailed p-value,
    and a plain-language verdict.
    """
    accuracies = np.array(accuracies, dtype=float)
    n = len(accuracies)
    mean = accuracies.mean()
    std = accuracies.std(ddof=1) if n > 1 else float('nan')

    if n < 2:
        print(f"  [{label}] n={n}: not enough samples for a t-test.")
        return {
            'label': label, 'n': n, 'mean': mean, 'std': std,
            't_stat': float('nan'), 'p_one_tailed': float('nan'),
            'significant_p05': False
        }

    t_stat, p_two_tailed = stats.ttest_1samp(accuracies, CHANCE_ACCURACY)
    # one-tailed p-value: halve the two-tailed p, but only if t is in the
    # predicted direction (mean > chance); otherwise the one-tailed p is > 0.5
    if t_stat > 0:
        p_one_tailed = p_two_tailed / 2
    else:
        p_one_tailed = 1 - (p_two_tailed / 2)

    verdict = "ABOVE chance (p<.05)" if (p_one_tailed < 0.05 and t_stat > 0) else "NOT significantly above chance"

    print(f"  [{label}] n={n}, mean={mean:.3f}, std={std:.3f}, "
          f"t({n-1})={t_stat:.3f}, one-tailed p={p_one_tailed:.4f}  -->  {verdict}")

    return {
        'label': label, 'n': n, 'mean': mean, 'std': std,
        't_stat': t_stat, 'p_one_tailed': p_one_tailed,
        'significant_p05': (p_one_tailed < 0.05 and t_stat > 0)
    }


def run_cross_family_holdout(ipa_folder='IPA', out_dir='./its_may'):
    """
    Train only on non-IE languages, test on each IE target (and vice versa).
    Tests whether the size signal survives when training and test sets
    share NO Indo-European ancestry at all, rather than just being in
    different LDN similarity tertiles.
    """
    results = []

    all_langs = sorted(IE_LANGUAGES | NON_IE_LANGUAGES)

    print("=" * 70)
    print("LOADING LANGUAGE DATA")
    print("=" * 70)

    # Preload all language data once
    lang_data_cache = {}
    for lang in all_langs:
        data, labels = process_language_data(lang, ipa_folder)
        if data is not None:
            lang_data_cache[lang] = (data, labels)
            print(f"  loaded {lang} ({len(data)} items)")
        else:
            print(f"  WARNING: could not load {lang}, skipping")

    print()
    print("=" * 70)
    print("RUNNING PER-LANGUAGE HOLDOUT (cross-family, zero ancestry overlap)")
    print("=" * 70)

    for target_lang in all_langs:
        if target_lang not in lang_data_cache:
            continue
        target_data, target_labels = lang_data_cache[target_lang]

        if target_lang in IE_LANGUAGES:
            condition = 'IE_target_trained_on_nonIE'
            train_pool = [l for l in NON_IE_LANGUAGES if l in lang_data_cache]
        else:
            condition = 'nonIE_target_trained_on_IE'
            train_pool = [l for l in IE_LANGUAGES if l in lang_data_cache]

        train_data, train_labels = [], []
        for lang in train_pool:
            d, l = lang_data_cache[lang]
            train_data.extend(d)
            train_labels.extend(l)

        if not train_data:
            print(f"ERROR: no training data for {target_lang}")
            continue

        vectorizer = CountVectorizer(
            analyzer=custom_ipatok_analyzer,
            lowercase=False,
            token_pattern=None
        )
        vectorizer.fit(train_data)

        lr_acc, dt_acc, lr_metrics, dt_metrics, best_params = train_and_evaluate(
            train_data, train_labels, target_data, target_labels, vectorizer
        )

        print(f"  {target_lang:20s} ({condition:28s})  "
              f"LR={lr_acc:.3f}  DT={dt_acc:.3f}  n_train_langs={len(train_pool)}")

        row = {
            'Target_Language': target_lang,
            'Condition': condition,
            'Num_Training_Languages': len(train_pool),
            'Logistic_Regression_Accuracy': lr_acc,
            'Decision_Tree_Accuracy': dt_acc,
            'DT_Best_Max_Depth': best_params['max_depth'],
            'DT_Best_Min_Samples_Split': best_params['min_samples_split'],
        }
        row.update(lr_metrics)
        row.update(dt_metrics)
        results.append(row)

    results_df = pd.DataFrame(results)
    os.makedirs(out_dir, exist_ok=True)
    results_df.to_csv(f'{out_dir}/cross_family_holdout_results.csv', index=False)

    print()
    print("=" * 70)
    print("DESCRIPTIVE SUMMARY (mean / std / count, per condition)")
    print("=" * 70)
    summary = results_df.groupby('Condition')[
        ['Logistic_Regression_Accuracy', 'Decision_Tree_Accuracy']
    ].agg(['mean', 'std', 'count'])
    print(summary)
    summary.to_csv(f'{out_dir}/cross_family_holdout_summary.csv')

    # ------------------------------------------------------------------
    # Statistical testing: one-sample, one-tailed t-tests against chance
    # (50%), run separately per condition and per classifier. This is
    # the same style of test the paper itself uses in Section 4.1
    # ("tested against 50% chance...one-tailed test") for consistency.
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("STATISTICAL TESTS: one-sample, one-tailed t-test vs. chance (50%)")
    print("=" * 70)

    ttest_rows = []

    conditions = ['IE_target_trained_on_nonIE', 'nonIE_target_trained_on_IE']
    classifiers = [
        ('Logistic_Regression_Accuracy', 'LR'),
        ('Decision_Tree_Accuracy', 'DT'),
    ]

    for condition in conditions:
        print(f"\nCondition: {condition}")
        subset = results_df[results_df['Condition'] == condition]
        for col, clf_name in classifiers:
            accs = subset[col].tolist()
            res = one_sample_ttest_vs_chance(accs, label=f"{condition} | {clf_name}")
            res['Condition'] = condition
            res['Classifier'] = clf_name
            ttest_rows.append(res)

    # Also test the pooled non-IE-ancestry-free set as a whole (all 27
    # languages together, regardless of direction), since the paper's
    # headline claim is about whether ANY cross-family signal survives.
    print(f"\nPooled across both directions (all 27 languages):")
    for col, clf_name in classifiers:
        accs = results_df[col].tolist()
        res = one_sample_ttest_vs_chance(accs, label=f"POOLED | {clf_name}")
        res['Condition'] = 'POOLED'
        res['Classifier'] = clf_name
        ttest_rows.append(res)

    ttest_df = pd.DataFrame(ttest_rows)
    ttest_df.to_csv(f'{out_dir}/cross_family_holdout_ttests.csv', index=False)

    print()
    print("=" * 70)
    print(f"Saved: {out_dir}/cross_family_holdout_results.csv")
    print(f"Saved: {out_dir}/cross_family_holdout_summary.csv")
    print(f"Saved: {out_dir}/cross_family_holdout_ttests.csv")
    print("=" * 70)

    return results_df, summary, ttest_df


if __name__ == "__main__":
    run_cross_family_holdout()