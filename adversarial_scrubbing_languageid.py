"""
Adversarial Sound Symbolism Training - GRADIENT REVERSAL VERSION
Baseline: Multi-task (learn size + language ID)
Adversarial: Learn size, scrub LANGUAGE IDENTITY via gradient reversal

--- LANG-ID CHANGE from original ---
Instead of suppressing 3-way similarity bins, the adversary suppresses
26-way language identity directly. No bin_lookup_csv needed.
Changes marked with # --- LANG-ID CHANGE ---
"""
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from transformers import BertModel
from tokenizer import IpatokHFTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold



# GRADIENT REVERSAL LAYER

class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        """
        Forward pass is identity; we just stash lambda_ for the backward.
        """
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass multiplies gradient by -lambda_.
        This makes the encoder *maximize* the adversary's loss.
        """
        lambda_ = ctx.lambda_
        return -lambda_ * grad_output, None  # None for lambda_ (no grad)


def grad_reverse(x, lambda_):
    return GradientReversal.apply(x, lambda_)



# DATASET
class IPADataset(Dataset):
    def __init__(self, df, tokenizer, max_length=64):
        self.texts = df["transcription"].astype(str).tolist()
        self.size_labels = torch.tensor(df["label"].values, dtype=torch.long)
        # --- LANG-ID CHANGE: lang_id instead of bin_id ---
        self.lang_labels = torch.tensor(df["lang_id"].values, dtype=torch.long)

        self.encodings = tokenizer(
            self.texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.size_labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        # --- LANG-ID CHANGE ---
        return item, self.size_labels[idx], self.lang_labels[idx]


# --- LANG-ID CHANGE: simple dataset for probe embedding extraction ---
class ProbeDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=64):
        self.texts = df["transcription"].astype(str).tolist()
        self.lang_labels = torch.tensor(df["lang_id"].values, dtype=torch.long)

        self.encodings = tokenizer(
            self.texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.lang_labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        return item, self.lang_labels[idx]


# MODEL

class AdversarialModel(nn.Module):
    # --- LANG-ID CHANGE: num_bins -> num_langs ---
    def __init__(self, bert_path, embedding_dim=64, num_langs=26, dropout=0.4):
        super().__init__()

        # Frozen BERT
        self.bert = BertModel.from_pretrained(bert_path)
        for param in self.bert.parameters():
            param.requires_grad = False

        bert_dim = self.bert.config.hidden_size

        # Trainable projection (encoder E)
        self.projection = nn.Linear(bert_dim, embedding_dim)

        # Dropout on shared embedding
        self.dropout = nn.Dropout(dropout)

        # Size head (classifier C)
        self.size_head = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

        # --- LANG-ID CHANGE: Language head (adversary A), 26-way ---
        self.lang_head = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_langs),
        )

    def get_embeddings(self, input_ids, attention_mask, token_type_ids=None):
        """Get embeddings from frozen BERT + trainable projection."""
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            # Mean pooling over non-pad tokens
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)

        # Trainable projection (gets gradients)
        embeddings = self.projection(pooled)
        return embeddings

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        lambda_adv: float = 0.0,
        use_adversarial: bool = False,
    ):
        """
        If use_adversarial and lambda_adv > 0:
          - Size head sees normal embeddings
          - Lang head sees embeddings through Gradient Reversal
            (which flips gradients into the encoder)

        If not:
          - Both heads see normal embeddings (standard multi-task).
        """
        embeddings = self.get_embeddings(input_ids, attention_mask, token_type_ids)
        dropped = self.dropout(embeddings)

        # Size prediction (always standard)
        size_logits = self.size_head(dropped)

        # --- LANG-ID CHANGE: lang_head instead of bin_head ---
        if use_adversarial and lambda_adv > 0:
            lang_input = grad_reverse(dropped, lambda_adv)
        else:
            lang_input = dropped

        lang_logits = self.lang_head(lang_input)

        return size_logits, lang_logits



# TRAINING
def train_epoch(
    model,
    loader,
    proj_optimizer,
    size_optimizer,
    lang_optimizer,    # --- LANG-ID CHANGE: bin_optimizer -> lang_optimizer ---
    device,
    lambda_adv,
    use_adversarial,
):
    """
    BASELINE (use_adversarial=False OR lambda_adv=0):
      - Multi-task: learn size AND language ID together
      - Loss = size_loss + lang_loss
      - Both size and lang acc should go up

    ADVERSARIAL (use_adversarial=True and lambda_adv>0):
      - Gradient reversal on the language branch:
          * Lang head tries to predict language (minimize lang_loss)
          * Encoder (projection) sees flipped gradient, so it
            tries to make languages *hard to predict*
      - Loss (w.r.t. heads) is still size_loss + lang_loss.
        The "adversarial" part happens in the backward pass.
    """
    model.train()

    total_size_loss = 0.0
    total_lang_loss = 0.0
    size_correct = 0
    lang_correct = 0
    total = 0

    size_criterion = nn.CrossEntropyLoss()
    lang_criterion = nn.CrossEntropyLoss()

    # --- LANG-ID CHANGE: bin_labels -> lang_labels throughout ---
    for inputs, size_labels, lang_labels in loader:
        inputs = {k: v.to(device) for k, v in inputs.items()}
        size_labels = size_labels.to(device)
        lang_labels = lang_labels.to(device)

        proj_optimizer.zero_grad()
        size_optimizer.zero_grad()
        lang_optimizer.zero_grad()

        size_logits, lang_logits = model(
            **inputs,
            lambda_adv=lambda_adv if use_adversarial else 0.0,
            use_adversarial=use_adversarial,
        )

        size_loss = size_criterion(size_logits, size_labels)
        lang_loss = lang_criterion(lang_logits, lang_labels)

        # Same loss form in both modes; GRL changes how lang_loss
        # gradients flow into the encoder.
        loss = size_loss + lang_loss

        loss.backward()
        proj_optimizer.step()
        size_optimizer.step()
        lang_optimizer.step()

        # Track metrics
        total_size_loss += size_loss.item()
        total_lang_loss += lang_loss.item()

        with torch.no_grad():
            size_preds = size_logits.argmax(1)
            lang_preds = lang_logits.argmax(1)
            size_correct += (size_preds == size_labels).sum().item()
            lang_correct += (lang_preds == lang_labels).sum().item()
            total += len(size_labels)

    return {
        "size_loss": total_size_loss / len(loader),
        "lang_loss": total_lang_loss / len(loader),
        "size_acc": size_correct / total,
        "lang_acc": lang_correct / total,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    """
    Evaluate on a loader (no adversarial gradients active).

    NOTE: We only care about SIZE on test;
    lang labels on test are dummy and ignored.
    """
    model.eval()

    size_correct = 0
    total = 0

    for inputs, size_labels, _ in loader:  # ignore lang_labels
        inputs = {k: v.to(device) for k, v in inputs.items()}
        size_labels = size_labels.to(device)

        size_logits, _ = model(**inputs)

        size_preds = size_logits.argmax(1)
        size_correct += (size_preds == size_labels).sum().item()
        total += len(size_labels)

    return {
        "size_acc": size_correct / total,
    }


# --- LANG-ID CHANGE: embedding extraction for post-hoc probe ---
@torch.no_grad()
def extract_embeddings(model, loader, device):
    """Extract 64-dim embeddings for all words in loader."""
    model.eval()
    all_embeddings = []

    for inputs, _ in loader:
        inputs = {k: v.to(device) for k, v in inputs.items()}
        embeddings = model.get_embeddings(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            token_type_ids=inputs.get("token_type_ids"),
        )
        all_embeddings.append(embeddings.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)



# DATA LOADING
# --- LANG-ID CHANGE: no bin_lookup_csv, assigns lang_id directly ---

def load_data_for_language(corpus_csv, target_language):
    """Load data for leave-one-language-out with language IDs instead of bins."""
    corpus = pd.read_csv(corpus_csv)

    # Normalize
    corpus["lang_name"] = corpus["lang_name"].str.strip().str.lower()
    target_language = target_language.strip().lower()

    # Train = other languages, Test = target language
    train_df = corpus[corpus["lang_name"] != target_language].copy()
    test_df = corpus[corpus["lang_name"] == target_language].copy()

    # --- LANG-ID CHANGE: assign lang_id 0-25 for the 26 training languages ---
    train_langs = sorted(train_df["lang_name"].unique())
    lang_to_id = {lang: i for i, lang in enumerate(train_langs)}
    train_df["lang_id"] = train_df["lang_name"].map(lang_to_id)

    num_train_langs = len(train_langs)

    # Dummy lang_id for test (required by Dataset, but NOT used for evaluation)
    test_df["lang_id"] = 0

    print(f"Target: {target_language} | Train: {len(train_df)} ({num_train_langs} langs) | Test: {len(test_df)}")

    return train_df, test_df, num_train_langs

#train adversary
def train_one_language(
    target_language, corpus_csv, config, output_dir, tokenizer, seed=42
):
    """
    Train model for one target language.

    - Uses Ganin-style lambda ramp:
        p = epoch / epochs
        lambda_epoch = lambda_max * (2 / (1 + exp(-10p)) - 1)
    - No validation split
    - Logs train + test SIZE metrics per epoch (plus lambda ramp) to CSV
    - Runs for a fixed number of epochs (no early stopping)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(output_dir, exist_ok=True)

    use_adv = config["use_adversarial"] and config["lambda"] > 0
    mode = "ADVERSARIAL (GRL, lang-ID)" if use_adv else "BASELINE (multi-task, lang-ID)"

    print(f"\n{'='*60}")
    print(f"Target: {target_language}")
    print(f"Mode: {mode} | Lambda_max: {config['lambda']}")
    print(f"{'='*60}")

    # --- LANG-ID CHANGE: no bin_lookup_csv ---
    train_df, test_df, num_train_langs = load_data_for_language(
        corpus_csv, target_language
    )

    lang_chance = 1.0 / num_train_langs
    print(f"Language adversary: {num_train_langs} classes (chance = {lang_chance:.1%})")

    # Datasets
    train_ds = IPADataset(train_df, tokenizer, config["max_length"])
    test_ds = IPADataset(test_df, tokenizer, config["max_length"])

    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=config["batch_size"], shuffle=False
    )

    # Model
    # --- LANG-ID CHANGE: num_langs instead of num_bins ---
    model = AdversarialModel(
        bert_path=config["bert_path"],
        embedding_dim=config["embedding_dim"],
        num_langs=num_train_langs,
        dropout=config["dropout"],
    ).to(device)

    # Optimizers
    # --- LANG-ID CHANGE: lang_head instead of bin_head ---
    proj_optimizer = optim.Adam(model.projection.parameters(), lr=config["lr"])
    size_optimizer = optim.Adam(model.size_head.parameters(), lr=config["lr"])
    lang_optimizer = optim.Adam(model.lang_head.parameters(), lr=config["lr"])

    history = []

    for epoch in range(1, config["epochs"] + 1):
        # ---------------- Lambda ramp (Ganin schedule) ----------------
        p = epoch / config["epochs"]  # progress in [0,1]
        lambda_epoch = config["lambda"] * (
            2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
        )
        lambda_epoch = float(lambda_epoch)

        # TRAIN
        train_metrics = train_epoch(
            model,
            train_loader,
            proj_optimizer,
            size_optimizer,
            lang_optimizer,
            device,
            lambda_epoch,
            config["use_adversarial"],
        )

        # TEST (size only, no lang metric)
        test_metrics = evaluate(model, test_loader, device)

        # --- LANG-ID CHANGE: print lang_acc instead of bin_acc ---
        print(
            f"[Epoch {epoch:2d}] λ(t)={lambda_epoch:.3f} | "
            f"Train: Size={train_metrics['size_acc']:.3f} Lang={train_metrics['lang_acc']:.3f} | "
            f"Test: Size={test_metrics['size_acc']:.3f}"
        )

        # Log per-epoch metrics (including lambda) for CSV
        history.append(
            {
                "epoch": epoch,
                "lambda_max": config["lambda"],
                "lambda_epoch": lambda_epoch,
                "train_size_loss": train_metrics["size_loss"],
                "train_lang_loss": train_metrics["lang_loss"],
                "train_size_acc": train_metrics["size_acc"],
                "train_lang_acc": train_metrics["lang_acc"],
                "test_size_acc": test_metrics["size_acc"],
            }
        )

    # Convert history to DataFrame & save per-language CSV
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(
        os.path.join(output_dir, f"{target_language}_metrics.csv"), index=False
    )

    last_row = hist_df.iloc[-1]

    print(
        f"Done: {target_language} | "
        f"Final epoch={int(last_row['epoch'])} "
        f"(TestSize={last_row['test_size_acc']:.3f}, "
        f"TrainSize={last_row['train_size_acc']:.3f}, "
        f"TrainLang={last_row['train_lang_acc']:.3f})\n"
    )

    # linear probe
    probe_df = train_df.copy()
    probe_ds = ProbeDataset(probe_df, tokenizer, config["max_length"])
    probe_loader = DataLoader(
        probe_ds, batch_size=config["batch_size"], shuffle=False
    )

    train_embeddings = extract_embeddings(model, probe_loader, device)
    train_lang_labels = probe_df["lang_id"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probe_scores = cross_val_score(
        LogisticRegression(max_iter=2000, random_state=42),
        train_embeddings, train_lang_labels, cv=cv, scoring="accuracy"
    )
    probe_acc = probe_scores.mean()
    probe_std = probe_scores.std()

    print(
        f"  POST-HOC PROBE ({target_language} held out): "
        f"{probe_acc:.1%} ± {probe_std:.1%}  (chance: {lang_chance:.1%})\n"
    )

    return {
        "language": target_language,
        "lambda_max": config["lambda"],
        "final_test_size_acc": float(last_row["test_size_acc"]),
        "final_train_size_acc": float(last_row["train_size_acc"]),
        "final_train_lang_acc": float(last_row["train_lang_acc"]),
        "probe_accuracy": probe_acc,
        "probe_std": probe_std,
    }
#main loop
def run_all_languages(corpus_csv, config, output_dir, num_runs=5):
    """Run experiment on all languages"""

    corpus = pd.read_csv(corpus_csv)
    languages = sorted(corpus["lang_name"].str.strip().str.lower().unique())

    mode = (
        "ADVERSARIAL (GRL, lang-ID)"
        if config["use_adversarial"] and config["lambda"] > 0
        else "BASELINE (lang-ID)"
    )
    print(f"\n{'='*70}")
    print(f"Mode: {mode}")
    print(f"Running: {len(languages)} languages × {num_runs} runs")
    print(f"{'='*70}\n")

    # Save config
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    tokenizer = IpatokHFTokenizer.from_pretrained(config["bert_path"])
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    all_results = []

    for run_idx in range(num_runs):
        print(f"\n>>> RUN {run_idx + 1}/{num_runs}\n")

        for lang in languages:
            result = train_one_language(
                lang,
                corpus_csv,
                config,
                os.path.join(output_dir, f"run_{run_idx:02d}", lang),
                tokenizer=tokenizer,
                seed=42 + run_idx,
            )
            result["run"] = run_idx
            all_results.append(result)
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(output_dir, "all_results.csv"), index=False)
    probe_accs = df["probe_accuracy"].values
    print(f"\n{'='*70}")
    print(f"DONE! ({mode})")
    print(
        f"Avg Final Test Size Acc:  {df['final_test_size_acc'].mean():.4f} "
        f"± {df['final_test_size_acc'].std():.4f}"
    )
    print(
        f"Avg Final Train Size Acc: {df['final_train_size_acc'].mean():.4f} "
        f"± {df['final_train_size_acc'].std():.4f}"
    )
    print(
        f"Avg Final Train Lang Acc: {df['final_train_lang_acc'].mean():.4f} "
        f"± {df['final_train_lang_acc'].std():.4f}"
    )
    print(f"(Lang chance level: {1/26:.3f})")
    print()
    print(f"POST-HOC PROBE SUMMARY:")
    print(f"Mean probe accuracy:  {np.mean(probe_accs):.1%} ± {np.std(probe_accs):.1%}")
    print(f"Min: {np.min(probe_accs):.1%}  Max: {np.max(probe_accs):.1%}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    adversarial_config = {
        "bert_path": "bert-ipa-model",
        "embedding_dim": 64,
        "dropout": 0.1,
        "max_length": 64,
        "batch_size": 32,
        "epochs": 20,        # fixed 20 epochs
        "lr": 1e-4,
        "use_adversarial": True,  # set to True for adversarial GRL mode
        # lambda is the *max* GRL coefficient; ramped from ~0 -> lambda over epochs
        "lambda": 0.0,       # set to 1 for adv
    }

    # --- LANG-ID CHANGE: no bin_lookup_csv needed ---
    run_all_languages(
        corpus_csv="Data/corpus_combined_new.csv",
        config=adversarial_config,
        output_dir="langid_b",
        num_runs=1,
    )