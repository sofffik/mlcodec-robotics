# simulate.sh WAY SEED EPISODES ENVS    LeRobot's own evaluation of that checkpoint in LIBERO, same starts for every policy
O=runs/$1-$2; R='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
S=$(date +%s); lerobot-eval --policy.path=$O/checkpoints/last/pretrained_model --policy.n_action_steps=10 $DEV --rename_map="$R" --env.type=libero --env.task=libero_object $ENVARG --eval.batch_size=$4 --eval.n_episodes=$3 --seed=1000 --output_dir=evals/$1-$2 > $O.sim.txt 2>&1
echo "== sim $1 seed $2: exit $?, $(($(date +%s) - S)) s"; grep -E "Success rate|Error" $O.sim.txt | tail -3
