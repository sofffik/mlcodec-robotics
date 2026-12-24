# LeRobot's own training script on SmolVLA, same seed, up to four ways: plain (as LeRobot does it), pass (the frozen part without gradients),
# features (stored picture features), keys (stored keys and values). What a folder does not hold is left out.
# bash train_smolvla.sh PACKED STEPS BATCH WORKERS [CAMERA1 CAMERA2]        prints loss, time of the step, time waited for data, memory
F=$1; A=${5:-observation.images.up}; Z=${6:-observation.images.side}; M=$F/mrob
hide() { for k in features keys; do case " $* " in *" $k "*) [ -d $M/$k.away ] && mv $M/$k.away $M/$k;; *) [ -d $M/$k ] && mv $M/$k $M/$k.away;; esac; done; true; }
for way in ${WAYS:-plain pass features keys}; do O=$(mktemp -d)/run; W=; [ $way = plain ] && W=--plain; hide $way
[ $way = features -o $way = keys ] && [ ! -d $M/$way ] && continue
S=$(date +%s); python -m mlcodec_robotics train $W --dataset.repo_id=a/b --dataset.root=$F --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --rename_map="{\"$A\": \"observation.images.camera1\", \"$Z\": \"observation.images.camera2\"}" --output_dir=$O --steps=$2 --batch_size=$3 --num_workers=$4 --log_freq=${LOG:-20} --save_checkpoint=false --env_eval_freq=0 --seed=7 > $O.txt 2>&1
echo "== $way, $(($(date +%s) - S)) s with start"; grep -oE "(step:|loss:|updt_s:|data_s:|mem_gb:|smpl/s:)[^ ]*" $O.txt | paste -sd' ' | sed 's/step:/\nstep:/g' | grep step; grep -E "Error|error:" $O.txt | tail -4
done; hide features keys
