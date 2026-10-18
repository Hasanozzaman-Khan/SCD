# setup the environment
echo Setup the environment ...
set -e  # exit if error

# prepare folders
exp_path=exp
data_path=$exp_path/data
res_path=$exp_path/results
mkdir -p $exp_path $data_path $res_path

datasets_model="gpt4turbo gpt4o phi2 bloom_7b gemma_7b gptneo_2.7b llama2_13b opt_13b llama1_13b opt_2.7b"

datasets="xsum writing reddit"

scoring_models="gpt-j-6B falcon-7b qwen3-4b qwen3-1.7b orca-mini-3b"

base_models='likelihood logrank lrr Fast lastde lastde_D SpecDetect SpecDetect_D SWT SWT_TDA'

#evaluate divergence in the black-box setting
echo `date`, Evaluate models in the black-box setting:

for N in $datasets_model; do
    for D in $datasets; do
        for M in $scoring_models; do
            for BM in $base_models; do
                echo `date`, Evaluating on ${D}_${N}....
                python ./egtmat.py --reference_model_name ${M} --scoring_model_name ${M} --dataset $D --basemodel $BM \
                                    --dataset_file $data_path/${D}_${N} --output_file $res_path/${D}_${N}.${M}
            done
        done
    done
done