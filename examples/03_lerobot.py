"""Integration: train a policy with LeRobot straight from the packed folder; nothing is unpacked.

Goal      show that one import is all that changes in an existing LeRobot script
Input     lerobot/pusht_image from the Hugging Face Hub (32 MB); downloaded on the first run
Command   python examples/03_lerobot.py [FOLDER]        needs Python 3.12 or later, because LeRobot does
Runtime   about two minutes on a CPU after the download
"""

import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.feature_utils import dataset_to_policy_features

import mlcodec_robotics.storage  # noqa: F401  tells LeRobot about packed folders: the only new line
from mlcodec_robotics import pack


def run(folder):
    original, packed = folder / "pusht_image", folder / "packed"
    snapshot_download("lerobot/pusht_image", repo_type="dataset", local_dir=original)
    if not packed.exists():
        pack(original, packed)

    chunk = 16
    times = {"action": [i / 10 for i in range(chunk)]}  # PushT runs at 10 Hz
    data = LeRobotDataset("lerobot/pusht_image", root=packed, delta_timestamps=times)
    plain = LeRobotDataset("lerobot/pusht_image", root=original, delta_timestamps=times)
    for i in (0, 777, len(data) - 1):  # the same samples as from the original
        a, b = data[i], plain[i]
        assert all(torch.equal(a[k], b[k]) for k in b if isinstance(b[k], torch.Tensor))
    print(f"{len(data):,} samples; three of them compared with the original dataset: identical")

    features = dataset_to_policy_features(data.meta.features)
    outputs = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    inputs = {k: f for k, f in features.items() if k not in outputs}
    policy = ACTPolicy(
        ACTConfig(
            input_features=inputs,
            output_features=outputs,
            chunk_size=chunk,
            n_action_steps=chunk,
            dim_model=128,
            dim_feedforward=256,
            n_encoder_layers=1,
            pretrained_backbone_weights=None,
            device="cpu",
        )
    )
    normalize, _ = make_pre_post_processors(policy.config, dataset_stats=data.meta.stats)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    loader = torch.utils.data.DataLoader(data, batch_size=8, shuffle=True)
    for step, batch in zip(range(5), loader):
        loss, _ = policy.forward(normalize(batch))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(f"step {step}: loss {loss.item():.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
