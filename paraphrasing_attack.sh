# setup the environment
echo Setup the environment ...
set -e  # exit if error

# prepare folders
exp_path=exp
data_path=$exp_path/paraphrasing_data
res_path=$exp_path/paraphrasing_results
mkdir -p $exp_path $data_path $res_path

datasets_model="gpt4turbo"

datasets="xsum"

scoring_models="gpt-j-6B"

base_models='SWT'

#evaluate divergence in the black-box setting
echo `date`, Evaluate models in the black-box setting on paraphrase attack of SWD:

for N in $datasets_model; do
    for D in $datasets; do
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
echo `date`, Evaluate models in the black-box setting on paraphrase attack of SCD:
for N in $datasets_model; do
    for D in $datasets; do
        for M in $scoring_models; do
            for BM in $base_models; do
                echo `date`, Evaluating on ${D}_${N}....
                python ./scd_bi_ent.py --reference_model_name ${M} --scoring_model_name ${M} --dataset $D --basemodel $BM \
                                    --dataset_file $data_path/${D}_${N} --output_file $res_path/${D}_${N}.${M}
            done
        done
    done
done

base_models='likelihood logrank lrr Fast lastde lastde_D SpecDetect SpecDetect_D'
echo `date`, Evaluate models in the black-box setting on paraphrase attack baselines:
for N in $datasets_model; do
    for D in $datasets; do
        for M in $scoring_models; do
            for BM in $base_models; do
                echo `date`, Evaluating on ${D}_${N}....
                python ./scd_baselines.py --reference_model_name ${M} --scoring_model_name ${M} --dataset $D --basemodel $BM \
                                    --dataset_file $data_path/${D}_${N} --output_file $res_path/${D}_${N}.${M}
            done
        done
    done
done