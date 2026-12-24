# Does the faster training give an equally good policy?

Fine-tuning SmolVLA on the ten LIBERO-Object tasks in the ways the package offers, then LeRobot's own evaluation in the simulator. Linux with an NVIDIA GPU; forecast and decision rule: [PREDICTIONS](../../docs/PREDICTIONS.md).

    pip install . "lerobot[libero,smolvla]"                                        # the simulator needs cmake and libegl1
    hf download lerobot/libero --repo-type dataset --local-dir lib
    python benchmarks/libero/cut.py object                                         # 454 episodes, 66,984 frames; the videos are copied untouched
    python benchmarks/libero/base.py                                               # smolvla_base with the shapes of LIBERO, weights untouched
    python -m mlcodec_robotics pack object p
    python -m mlcodec_robotics features p --policy base --batch-size 64 --workers 8
    python -m mlcodec_robotics keys p --policy base --bits 8 --rename_map '{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
    MUJOCO_GL=egl bash -c 'for seed in 7 8; do for way in plain features keys; do bash benchmarks/libero/train.sh $way $seed 10000 32 p; bash benchmarks/libero/simulate.sh $way $seed 50 25; done; done'
    python benchmarks/libero/compare.py evals/plain-7,evals/plain-8 evals/features-7,evals/features-8 evals/keys-7,evals/keys-8

Three things that cost time: `smolvla_base` is written down for a robot with 6 joints, so LeRobot's evaluation refuses a LIBERO policy trained from it (`base.py`); the index of `lerobot/libero` lacks columns that LeRobot's
split tool needs (`cut.py`); in a notebook `MPLBACKEND` has to be unset, or the simulator does not start.
