The part of [mlcodec](https://github.com/sofffik/mlcodec) 0.2.12.post1 that this package uses, by the same author and under the same licence: `ints` and `rules` with their
three C libraries. It is copied so that the installation needs neither a second build nor a compiler on Linux. Change it in mlcodec first.

- `csrc/mlcodec/*` and `mlcodec_robotics/_mlcodec/{ints,rules,_fdlr,_tables}.py`: unchanged.
- `mlcodec_robotics/_mlcodec/__init__.py`: without the last lines, which import the parts for safetensors and PyTorch checkpoints.

Source: mlcodec-0.2.12.post1.tar.gz from PyPI, SHA-256 914a2dc8017fbbd20148ebff63f6fee7909795a98c67f9fc865323ea2ab1ad41.
