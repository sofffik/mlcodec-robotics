# Examples

Run them from the root of the repository after `pip install .`. CI runs the first three on every push.

| Example | Goal | Needs | Runtime |
|---|---|---|---|
| [01_numbers.py](01_numbers.py) | minimal: joint angles of many episodes in one file, one window read back | nothing | seconds |
| [02_dataset.py](02_dataset.py) | realistic: a public dataset packed, checked for damage and restored | download of 32 MB | about a minute |
| [03_lerobot.py](03_lerobot.py) | integration: LeRobot trains from the packed folder | Python 3.12, download of 32 MB | about two minutes |
| [04_smolvla.sh](04_smolvla.sh) | SmolVLA training with the frozen vision model computed once | NVIDIA GPU, 4 GB of disk | minutes |

Pass a folder to 02 and 03 to keep the download between runs. The data comes from the Hugging Face Hub and is not part of this repository.
