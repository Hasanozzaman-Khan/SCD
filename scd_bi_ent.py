import warnings
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*")

import random
import os
import numpy as np
import torch
import datasets
import torch.nn.functional as F
import tqdm
import argparse
import json
import scipy
import math
import jsonlines
import string
import time
import matplotlib.pyplot as plt

from transformers import BartTokenizerFast
from model import load_tokenizer, load_model
from data_builder import load_data
from metrics import get_roc_metrics, get_precision_recall_metrics

from ssqueezepy import ssq_cwt
from scipy.fftpack import fft,ifft

from TDA import BARTScorerSymmetricLogPPL


pct = 0.010
n = 10

bart_tokenizer = BartTokenizerFast.from_pretrained("facebook/bart-base")
assert bart_tokenizer.mask_token is not None, "Tokenizer has no mask token"
assert bart_tokenizer.mask_token == "<mask>", f"Unexpected mask token: {bart_tokenizer.mask_token}"


def ranked_groups(positions, pct, n):
    if not 0 < pct <= 1 or n < 1:
        raise ValueError("Use 0 < pct <= 1 and n >= 1")

    if not all(math.isfinite(v) for v in positions.values()):
        raise ValueError("Non-finite entropy")

    # Rank token positions by descending entropy
    order = sorted(
        positions,
        key=lambda j: (-positions[j], j)
    )

    # Number of tokens to mask per variant
    k = max(1, int(pct * len(order)))

    # Generate non-overlapping groups
    return [
        order[start:start+k]
        for start in range(0, min(len(order), n*k), k)
    ]


def aligned_scores(text, proxy_offsets, entropy,
                   bart_offsets, excluded):

    if len(entropy) != len(proxy_offsets) - 1:
        raise ValueError("Unexpected entropy length")

    sums = [0.0] * len(text)
    counts = [0] * len(text)

    # Map proxy entropy to character positions
    for (left, right), h in zip(proxy_offsets[1:], entropy):
        for c in range(left, right):
            if not text[c].isspace():
                sums[c] += h
                counts[c] += 1

    scores = {}

    # Map character-level entropy to BART tokens
    for j, (left, right) in enumerate(bart_offsets):

        span = text[left:right].strip()

        if j in excluded or not span:
            continue

        if all(ch in string.punctuation for ch in span):
            continue

        values = [
            sums[c] / counts[c]
            for c in range(left, right)
            if counts[c]
        ]

        if values:
            scores[j] = sum(values) / len(values)

    return scores


def make_variants(source, groups, mask_id):

    variants = []

    for group in groups:

        # Start from the original passage each time
        ids = source["input_ids"].clone()

        ids[group] = mask_id

        variants.append({
            "input_ids": ids,
            "attention_mask": source["attention_mask"].clone()
        })

    return variants


@torch.no_grad()
def prepare_ranked_variants(
        text,
        scoring_tokenizer,
        scoring_model,
        bart_tokenizer,
        device,
        pct,
        n):

    # Step 1: Tokenize using the proxy model
    encoded = scoring_tokenizer(
        text,
        return_offsets_mapping=True,
        return_token_type_ids=False,
        return_tensors="pt"
    )

    offsets = encoded.pop("offset_mapping")[0].tolist()
    encoded = encoded.to(device)

    if len(offsets) < 2:
        raise ValueError("No next-token prediction available")

    # Step 2: Compute predictive entropy
    logits = scoring_model(**encoded).logits[:, :-1]

    entropies = []

    for part in logits[0].split(32, dim=0):

        log_probs = torch.log_softmax(part.float(), dim=-1)

        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)

        entropies.extend(entropy.cpu().tolist())

    # Step 3: Tokenize using BART
    bart_tokens = bart_tokenizer(
        text,
        add_special_tokens=True,
        return_offsets_mapping=True,
        return_tensors="pt"
    )

    ids = bart_tokens["input_ids"][0]

    source = {
        "input_ids": ids,
        "attention_mask": bart_tokens["attention_mask"][0]
    }

    special_ids = set(bart_tokenizer.all_special_ids)

    excluded = {
        j for j, tid in enumerate(ids.tolist())
        if tid in special_ids
    }

    # Step 4: Align proxy entropy with BART tokens
    scores = aligned_scores(
        text,
        offsets,
        entropies,
        bart_tokens["offset_mapping"][0].tolist(),
        excluded
    )

    # Step 5: Rank and divide into non-overlapping groups
    groups = ranked_groups(scores, pct, n)

    if not groups:
        raise ValueError("No eligible tokens for masking")

    # Step 6: Generate ranked masking variants
    variants = make_variants(
        source,
        groups,
        bart_tokenizer.mask_token_id
    )

    return source, variants


def get_samples(logits, labels):
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1
    nsamples = 1000
    lprobs = torch.log_softmax(logits, dim=-1)
    distrib = torch.distributions.categorical.Categorical(logits=lprobs)
    samples_2 = distrib.sample([nsamples]).permute([1, 2, 0])
    return samples_2


def get_likelihood_sequence(logits, labels):
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1
    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    lprobs = torch.log_softmax(logits, dim=-1)
    log_likelihood = lprobs.gather(dim=-1, index=labels)
    return log_likelihood


################################ SWT ################################
def get_sampling_discrepancy_frequency(logits_ref, logits_score, labels, args):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    samples = get_samples(logits_ref, labels)
    log_likelihood_x = get_likelihood_sequence(logits_score, labels)
    log_likelihood_x_tilde = get_likelihood_sequence(logits_score, samples)

    lastde_x = get_swt_features(log_likelihood_x.detach().cpu().numpy())
    sampled_lastde = get_swt_features(log_likelihood_x_tilde.detach().cpu().numpy())

    miu_tilde = sampled_lastde.mean()
    sigma_tilde = sampled_lastde.std() + 1e-8
    discrepancy = (lastde_x - miu_tilde) / sigma_tilde
    return float(np.asarray(discrepancy).squeeze())

################################ SWT ################################
def get_swt_features(log_likelihood):
    log_likelihood = np.swapaxes(log_likelihood, 0, 2)
    log_likelihood = np.squeeze(log_likelihood, axis=-1)
    features = []
    for signal in log_likelihood:
        signal = signal - np.mean(signal)
        Tx, Wx, ssq_freqs, scales = ssq_cwt(signal, scales='log-piecewise', nv=16)
        energy = np.sum(np.abs(Tx)**2)
        features.append(-energy)        
    return np.array(features)



def get_score(logits_ref, logits_score, labels, source_tokens, perturbed_tokens, basemodel, attention_mask=None):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1

    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    ######################################################
    ######################################################
    valuesTDA = TDA_scorer.score(texts_x=perturbed_tokens, tokenized_y=source_tokens, batch_size=10)
    mean_values_TDA = np.mean(valuesTDA)
    mean_values_TDA = -mean_values_TDA
    ######################################################
    ######################################################

    mean_values_SWT = get_sampling_discrepancy_frequency(logits_ref, logits_score, labels, args)

    
    ################################################################
    if basemodel == "SWT_TDA":
        output_score = mean_values_SWT * math.pow(math.e, mean_values_TDA)
    
    ################################################################
    elif basemodel == "M_SCD":
        output_score = mean_values_SWT * mean_values_TDA
    ################################################################
    elif basemodel == "D_SCD":
        output_score = mean_values_SWT/mean_values_TDA
    ################################################################
    ################################################################
    else:
        output_score = mean_values_SWT * math.pow(math.e, mean_values_TDA)

    return output_score


def experiment():
    ################################################################
    ################################################################
    ################################################################
    ################################################################
    if args.reference_model_name != args.scoring_model_name:
        reference_tokenizer = load_tokenizer(args.reference_model_name, args.dataset, args.cache_dir)
        reference_model = load_model(args.reference_model_name, args.device, args.cache_dir)
        reference_model.eval()

    data = load_data(args.dataset_file)
    n_originals = len(data["original"])
    # start_time = time.time()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    results = []
    perturbed_original_tokens = []
    perturbed_sampled_tokens = []
    original_tokens = []
    sampled_tokens = []

    for text in tqdm.tqdm(
            data["original"],
            desc="perturb original",
            total=len(data["original"])):

        tok, variants = prepare_ranked_variants(
            text,
            scoring_tokenizer,
            scoring_model,
            bart_tokenizer,
            args.device,
            pct,
            n
        )

        original_tokens.append(tok)
        perturbed_original_tokens.append(variants)


    for text in tqdm.tqdm(
            data["sampled"],
            desc="perturb sampled",
            total=len(data["sampled"])):

        tok, variants = prepare_ranked_variants(
            text,
            scoring_tokenizer,
            scoring_model,
            bart_tokenizer,
            args.device,
            pct,
            n
        )

        sampled_tokens.append(tok)
        perturbed_sampled_tokens.append(variants)
            
    start_time = time.time()
    for idx in tqdm.tqdm(range(n_originals), desc="computing"):
        original_text = data["original"][idx]
        sampled_text = data["sampled"][idx]

        tokenized = scoring_tokenizer(
            original_text,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False
        ).to(args.device)

        labels = tokenized.input_ids[:, 1:]
        if labels.size(1) == 0:
            continue

        with torch.no_grad():
            logits_score = scoring_model(**tokenized).logits[:, :-1]

            if args.reference_model_name == args.scoring_model_name:
                logits_ref = logits_score
            else:
                ref_tok = reference_tokenizer(
                    original_text,
                    return_tensors="pt",
                    padding=True,
                    return_token_type_ids=False
                ).to(args.device)
                assert torch.all(ref_tok.input_ids[:, 1:] == labels)
                logits_ref = reference_model(**ref_tok).logits[:, :-1]

        #####################################################################
        #####################################################################
        original_crit = get_score(
            logits_ref,
            logits_score,
            labels,
            original_tokens[idx],
            perturbed_original_tokens[idx],
            args.basemodel,
            attention_mask=tokenized.attention_mask[:, :-1]
        )
        #####################################################################
        #####################################################################

        tokenized = scoring_tokenizer(
            sampled_text,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False
        ).to(args.device)

        labels = tokenized.input_ids[:, 1:]
        if labels.size(1) == 0:
            continue

        with torch.no_grad():
            logits_score = scoring_model(**tokenized).logits[:, :-1]

            if args.reference_model_name == args.scoring_model_name:
                logits_ref = logits_score
            else:
                ref_tok = reference_tokenizer(
                    sampled_text,
                    return_tensors="pt",
                    padding=True,
                    return_token_type_ids=False
                ).to(args.device)
                assert torch.all(ref_tok.input_ids[:, 1:] == labels)
                logits_ref = reference_model(**ref_tok).logits[:, :-1]

        #####################################################################
        #####################################################################
        sampled_crit = get_score(
            logits_ref,
            logits_score,
            labels,
            sampled_tokens[idx],
            perturbed_sampled_tokens[idx],
            args.basemodel,
            attention_mask=tokenized.attention_mask[:, :-1]
        )
        #####################################################################
        #####################################################################
        results.append({
            "original": original_text,
            "original_crit": original_crit,
            "sampled": sampled_text,
            "sampled_crit": sampled_crit
        })

    predictions = {
        "real": [x["original_crit"] for x in results],
        "samples": [x["sampled_crit"] for x in results],
    }

    fpr, tpr, roc_auc = get_roc_metrics(predictions["real"], predictions["samples"])
    p, r, pr_auc = get_precision_recall_metrics(predictions["real"], predictions["samples"])

    end_time = time.time()
    total_time = end_time - start_time

    name = args.basemodel
    n_samples = len(results)
    results_file = f"{args.output_file}.{name}.json"

    results_json = {
        "name": f"{name}_threshold",
        "info": {
            "n_samples": n_samples,
            "entropy_category": args.entropy_category,
            "pct": pct,
            "n_perturbations": n
        },
        "predictions": predictions,
        "metrics": {
            "roc_auc": roc_auc,
            "fpr": fpr,
            "tpr": tpr
        },
        "loss": 1 - pr_auc,
        "PR_AUC": pr_auc,
        "Time": total_time
    }

    os.makedirs(os.path.dirname(results_file) or ".", exist_ok=True)
    with open(results_file, "w") as fout:
        json.dump(results_json, fout)
        print(f"Results written into {results_file}")

    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"cost of time：{total_time:4f}")

    return roc_auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_file", type=str, default="data_test/pubmed")
    parser.add_argument("--dataset", type=str, default="pubmed")
    parser.add_argument("--dataset_file", type=str, default="data_test/pubmed_gpt-4")
    parser.add_argument("--reference_model_name", type=str, default="gpt2")
    parser.add_argument("--scoring_model_name", type=str, default="gpt-neo-2.7B")
    parser.add_argument("--basemodel", type=str, default="standalone")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--cache_dir", type=str, default="../cache")
    parser.add_argument("--entropy_category", type=str, default="HE", choices=["HE", "LE"])
    parser.add_argument('--embed_size', type=int, default=4)
    parser.add_argument('--epsilon', type=float, default=8)
    parser.add_argument('--tau_prime', type=int, default=15)
    args = parser.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    scoring_tokenizer = load_tokenizer(args.scoring_model_name, args.dataset, args.cache_dir)
    if not scoring_tokenizer.is_fast:
        raise ValueError(
            "Fast tokenizer required for character-offset alignment."
        )
    scoring_model = load_model(args.scoring_model_name, args.device, args.cache_dir)
    scoring_model.eval()
    base_tokenizer = scoring_tokenizer

    TDA_scorer = BARTScorerSymmetricLogPPL(device=args.device, checkpoint="facebook/bart-base")

    experiment()


