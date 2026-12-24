# LeRobot's own training script on a dataset and on its packed folder, same seed: the losses must agree, data_s is the time spent waiting for data.
# bash train_twice.sh FOLDER POLICY STEPS BATCH DEVICE WORKERS
F=$1; P=$2; for R in $F ${F}_packed; do O=$(mktemp -d)/run
python -m mlcodec_robotics train --dataset.repo_id=a/b --dataset.root=$R --policy.type=$P --policy.device=$5 --policy.push_to_hub=false --output_dir=$O --steps=$3 --batch_size=$4 --num_workers=$6 --log_freq=${LOG:-1} --save_checkpoint=false --env_eval_freq=0 --seed=7 > $O.txt 2>&1
echo "== $P $R"; grep -oE "(step:|loss:|updt_s:|data_s:|mem_gb:)[^ ]*" $O.txt | paste -sd' ' | sed 's/step:/\nstep:/g' | tail -${TAIL:-8}; grep -E "Error|error:" $O.txt | tail -3; done
