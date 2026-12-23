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

from transformers import BartTokenizer
from model import load_tokenizer, load_model
from data_builder import load_data
from metrics import get_roc_metrics, get_precision_recall_metrics

from ssqueezepy import ssq_cwt
from scipy.fftpack import fft,ifft
import fastMDE





def get_samples(logits, labels):
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1
    nsamples = 1000
    lprobs = torch.log_softmax(logits, dim=-1)
    distrib = torch.distributions.categorical.Categorical(logits=lprobs)
    samples_2 = distrib.sample([nsamples]).permute([1, 2, 0])
    return samples_2


def get_likelihood(logits, labels):
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1
    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    lprobs = torch.log_softmax(logits, dim=-1)
    log_likelihood = lprobs.gather(dim=-1, index=labels)
    return log_likelihood.mean(dim=1)


def get_likelihood_sequence(logits, labels):
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1
    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    lprobs = torch.log_softmax(logits, dim=-1)
    log_likelihood = lprobs.gather(dim=-1, index=labels)
    return log_likelihood


def get_logrank(logits, labels):
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1

    matches = (logits.argsort(-1, descending=True) == labels.unsqueeze(-1)).nonzero()
    assert matches.shape[1] == 3, f"Expected 3 dimensions in matches tensor, got {matches.shape}"
    ranks, timesteps = matches[:, -1], matches[:, -2]
    assert (timesteps == torch.arange(len(timesteps)).to(timesteps.device)).all(), "Expected one match per timestep"

    ranks = ranks.float() + 1
    ranks = torch.log(ranks)
    return -ranks.mean().item()

################################ SpecDetect ################################
def get_SpecDetect_features(log_likelihood):
    log_likelihood = np.swapaxes(log_likelihood, 0, 2)  # 先交换第0和第3维
    log_likelihood = np.squeeze(log_likelihood, axis=-1)
    log_likelihood = log_likelihood - np.mean(log_likelihood, axis=1, keepdims=True)
    N = log_likelihood.shape[1]
    # features = []
    fft_y_orig = fft(log_likelihood)
    power_half_y = (((np.abs(fft_y_orig))/N) ** 2)[:,:(int(N/2))]
    energy_total = np.sum(power_half_y, axis=1)
    return -energy_total

################################ SpecDetect ################################
def get_SpecDetect(logits_ref, logits_score, labels):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        # print(f"WARNING: vocabulary size mismatch {logits_ref.size(-1)} vs {logits_score.size(-1)}.")
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]
    log_likelihood_x = get_likelihood_sequence(logits_score, labels)
    SpecDetect_x = get_SpecDetect_features(log_likelihood_x.cpu().numpy())
    discrepancy = SpecDetect_x
    return float(np.asarray(discrepancy).squeeze())

################################ SpecDetect++ ################################
def get_SpecDetect_doubleplus(logits_ref, logits_score, labels):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        # print(f"WARNING: vocabulary size mismatch {logits_ref.size(-1)} vs {logits_score.size(-1)}.")
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]
    samples = get_samples(logits_ref, labels)
    log_likelihood_x = get_likelihood_sequence(logits_score, labels)
    log_likelihood_x_tilde = get_likelihood_sequence(logits_score, samples)
    SpecDetect_x = get_SpecDetect_features(log_likelihood_x.cpu().numpy())
    sampled_SpecDetect = get_SpecDetect_features(log_likelihood_x_tilde.cpu().numpy())
    miu_tilde = sampled_SpecDetect.mean(axis=0)
    sigma_tilde = sampled_SpecDetect.std(axis=0)
    discrepancy = (SpecDetect_x - miu_tilde) / sigma_tilde
    return float(np.asarray(discrepancy).squeeze())


################################ Lastde ################################
def get_lastde(log_likelihood, args):
    embed_size = args.embed_size
    epsilon = int(args.epsilon * log_likelihood.shape[1])
    tau_prime = args.tau_prime
    templl = log_likelihood.mean(dim=1)
    aggmde = fastMDE.get_tau_multiscale_DE(ori_data = log_likelihood, embed_size=embed_size, epsilon=epsilon, tau_prime=tau_prime)
    lastde = templl / aggmde 
    return lastde

################################ Lastde ################################
def get_lastde_only(logits_ref, logits_score, labels, args):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    log_likelihood_x = get_likelihood_sequence(logits_score, labels)
    lastde_x = get_lastde(log_likelihood_x, args)
    discrepancy = lastde_x
    return float(discrepancy.squeeze().item())

################################ Lastde++ ################################
def get_lastde_doubleplus(logits_ref, logits_score, labels, args):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        # print(f"WARNING: vocabulary size mismatch {logits_ref.size(-1)} vs {logits_score.size(-1)}.")
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    samples = get_samples(logits_ref, labels)
    log_likelihood_x = get_likelihood_sequence(logits_score, labels)
    log_likelihood_x_tilde = get_likelihood_sequence(logits_score, samples)


    # lastde
    lastde_x = get_lastde(log_likelihood_x, args)
    sampled_lastde = get_lastde(log_likelihood_x_tilde, args)

    miu_tilde = sampled_lastde.mean()
    sigma_tilde = sampled_lastde.std()
    discrepancy = (lastde_x - miu_tilde) / sigma_tilde
    return float(discrepancy.squeeze().item())



def get_score(logits_ref, logits_score, labels, basemodel, attention_mask=None):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1

    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    samples_2 = get_samples(logits_ref, labels)

    log_likelihood_x = get_likelihood(logits_score, labels)
    log_rank_x = get_logrank(logits_score, labels)
    log_likelihood_x_tilde = get_likelihood(logits_score, samples_2)
    miu_tilde = log_likelihood_x_tilde.mean(dim=-1)
    sigma_tilde = log_likelihood_x_tilde.std(dim=-1)

    
    ############################################################################
    ################################ SpecDetect ################################
    mean_values_SpecDetect = get_SpecDetect(logits_ref, logits_score, labels)
    ################################ SpecDetect++ ################################
    mean_values_SpecDetect_doubleplus = get_SpecDetect_doubleplus(logits_ref, logits_score, labels)

    ################################ Lastde ##################################
    mean_values_lastde = get_lastde_only(logits_ref, logits_score, labels,args)
    ################################ Lastde++ ################################
    mean_values_lastde_doubleplus = get_lastde_doubleplus(logits_ref, logits_score, labels, args)
    
    
    ################################################################
    ################################################################
    if basemodel == "likelihood":
        output_score = log_likelihood_x.squeeze(-1).item()
    ################################################################
    elif basemodel == 'logrank':
        output_score = log_rank_x
    ################################################################
    elif basemodel == 'lrr':
        output_score = (log_likelihood_x.squeeze(-1).item() / log_rank_x)
    ################################################################
    elif basemodel == 'Fast':
        output_score = ((log_likelihood_x.squeeze(-1).item() - miu_tilde.item()) / (sigma_tilde.item()))
    ################################################################
    elif basemodel == "SpecDetect":
        output_score = mean_values_SpecDetect
    ################################################################
    elif basemodel == "SpecDetect_D":
        output_score = mean_values_SpecDetect_doubleplus
    ################################################################
    elif basemodel == "lastde":
            output_score = mean_values_lastde
    ################################################################
    elif basemodel == "lastde_D":
            output_score = mean_values_lastde_doubleplus
    else:
        output_score = log_likelihood_x.squeeze(-1).item()

    return output_score


def experiment():
    if args.reference_model_name != args.scoring_model_name:
        reference_tokenizer = load_tokenizer(args.reference_model_name, args.dataset, args.cache_dir)
        reference_model = load_model(args.reference_model_name, args.device, args.cache_dir)
        reference_model.eval()

    data = load_data(args.dataset_file)
    n_originals = len(data["original"])
    # start_time = time.time()

    results = []
            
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
            "n_samples": n_samples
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
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--cache_dir", type=str, default="../cache")
    parser.add_argument('--embed_size', type=int, default=4)
    parser.add_argument('--epsilon', type=float, default=8)
    parser.add_argument('--tau_prime', type=int, default=15)
    args = parser.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    scoring_tokenizer = load_tokenizer(args.scoring_model_name, args.dataset, args.cache_dir)
    scoring_model = load_model(args.scoring_model_name, args.device, args.cache_dir)
    scoring_model.eval()



    experiment()


