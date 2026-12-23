SWD and SCD
This code is for paper "SCD: Training-Free Spectral–Contextual Discrepancy Reveals LLM-Generated Text".

Data
Following folders are created for experiments:
./exp 
./exp/data
./exp/results
./exp/cross_data
./exp/cross_results
./exp/paraphrasing_data
./exp/paraphrasing_results

Models loading
If you want to load models locally, place the files for the bart-base model in the 'facebook' directory.
For experiments with Open-Source LLMs, Please download models and create directories in the following format:
gpt-neo-2.7B: 'EleutherAI/gpt-neo-2.7B',
falcon-7b: 'tiiuae/falcon-7b',
qwen3-4b: 'Qwen/Qwen3-4B',
qwen3-1.7b: 'Qwen/Qwen3-1.7B'
orca-mini-3b: 'pankajmathur/orca_mini_3b'
gpt-j-6B: 'EleutherAI/gpt-j-6B'

I have used all the models in my experiments.

Environment
Python Version: 3.11.13
PyTorch Version: 2.9.0+cu128
GPU: NVIDIA RTX-5060 GPU with 8GB memory

Install these libraries afte python and pytorch installation:
random, os, numpy, datasets, tqdm, argparse, json, scipy, math, jsonlines, matplotlib, transformers

Demo
Please run following commands fron git-bash:
Run .sh files.
For cross language valindation run following commands fron git-bash:
sh cross_lan_black_box.sh
For paraphrasing attack experiments run following commands fron git-bash:
sh paraphrasing_attack.sh