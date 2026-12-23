# setup the environment
echo Setup the environment ...
set -e  # exit if error

# prepare folders
exp_path=exp
data_path=$exp_path/cross_data
res_path=$exp_path/cross_results
mkdir -p $exp_path $data_path $res_path

datasets="german russian chinese"

scoring_models="gpt-j-6B"

base_models='SWT'
#evaluate divergence in the black-box setting
echo `date`, Evaluate models in the black-box setting of SWD:

for D in $datasets; do
    # Select the model according to the dataset
    if [ "$D" = "german" ]; then
        datasets_model="qwen3-4b"
    else
        datasets_model="falcon-7b"
    fi
    for N in $datasets_model; do
        for M in $scoring_models; do
            for BM in $base_models; do
                echo `date`, Evaluating on ${D}_${N}....
                python ./swd.py --reference_model_name ${M} --scoring_model_name ${M} --dataset $D --basemodel $BM \
                                    --dataset_file $data_path/${D}_${N} --output_file $res_path/${D}_${N}.${M}
            done
        done
    done
done


base_models='SWT_TDA'
#evaluate divergence in the black-box setting
echo `date`, Evaluate models in the black-box setting of SCD:

for D in $datasets; do
    # Select the model according to the dataset
    if [ "$D" = "german" ]; then
        datasets_model="qwen3-4b"
    else
        datasets_model="falcon-7b"
    fi
    for N in $datasets_model; do
        for M in $scoring_models; do
            for BM in $base_models; do
                echo `date`, Evaluating on ${D}_${N}....
                python ./scd_bi_ent.py --reference_model_name ${M} --scoring_model_name ${M} --dataset $D --basemodel $BM \
                                    --dataset_file $data_path/${D}_${N} --output_file $res_path/${D}_${N}.${M}
            done
        done
    done
done


base_models='likelihood logrank lrr SpecDetect SpecDetect_D SWT SWT_TDA'
#evaluate divergence in the black-box setting
echo `date`, Evaluate models in the black-box setting of baselines:

for D in $datasets; do
    # Select the model according to the dataset
    if [ "$D" = "german" ]; then
        datasets_model="qwen3-4b"
    else
        datasets_model="falcon-7b"
    fi
    for N in $datasets_model; do
        for M in $scoring_models; do
            for BM in $base_models; do
                echo `date`, Evaluating on ${D}_${N}....
                python ./scd_baselines.py --reference_model_name ${M} --scoring_model_name ${M} --dataset $D --basemodel $BM \
                                    --dataset_file $data_path/${D}_${N} --output_file $res_path/${D}_${N}.${M}
            done
        done
    done
done