# train.sh WAY SEED STEPS BATCH PACKED    one training run, its checkpoint under runs/WAY-SEED; LeRobot's own script and defaults
way=$1; seed=$2; F=$5; M=$F/mrob; O=runs/$way-$seed; W=; [ $way = plain ] && W=--plain; mkdir -p runs; rm -rf $O
hide() { for k in features keys; do case " $* " in *" $k "*) [ -d $M/$k.away ] && mv $M/$k.away $M/$k;; *) [ -d $M/$k ] && mv $M/$k $M/$k.away;; esac; done; true; }
case $way in keys) hide features keys;; features) hide features;; *) hide;; esac
R='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
[ $way = plain ] || [ -d $M/$way ] || { echo "== $way: NOT THERE, not trained"; hide features keys; exit 5; }
S=$(date +%s); python -m mlcodec_robotics train $W --dataset.repo_id=a/b --dataset.root=$F --policy.path=base --policy.push_to_hub=false $DEV --rename_map="$R" --output_dir=$O --steps=$3 --batch_size=$4 --num_workers=${NW:-$(nproc)} --log_freq=${LOG:-500} --save_checkpoint=true --save_freq=$3 --env_eval_freq=0 --seed=$seed > $O.txt 2>&1
echo "== $way seed $seed: exit $?, $(($(date +%s) - S)) s with start"; grep -oE "(step:|loss:|updt_s:|data_s:|mem_gb:)[^ ]*" $O.txt | paste -sd' ' | sed 's/step:/\nstep:/g' | grep step; grep -E "Error|error:" $O.txt | tail -4; grep -i "stored" $O.txt | head -3; ls $O/checkpoints
hide features keys
