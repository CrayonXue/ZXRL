# ZXRL

[![arXiv](https://img.shields.io/badge/arXiv-2612.07437-b31b1b.svg)](https://arxiv.org/abs/2612.07437)

Reinforcement learning for quantum circuit extraction and optimization using ZX-calculus.
The extractor learns to turn ZX-diagrams into circuit-like form. The optimizer learns
rewrite sequences and uses a learned extractor for circuit readout.

Paper: [End-to-End Machine Learning Method of Optimizing Quantum Circuit using ZX-Calculus](https://arxiv.org/abs/2612.07437).

## Installation

Create a Python environment and install the dependencies from [requirements.txt](requirements.txt):

```bash
python -m pip install -r requirements.txt
```

Run commands and start Jupyter from this repository's root so Python can import `Training`:

```bash
python -m jupyterlab notebook.ipynb
```

## Quick start

[notebook.ipynb](notebook.ipynb) demonstrates the workflow in order:

1. Create a ZX environment and apply a rewrite action.
2. Generate a random circuit bank and transformed graph bank.
3. Generate expert trajectories for supervised pretraining.
4. Train a small PPO extractor and locate its saved `last.ckpt`.
5. Generate a separate evaluation bank, evaluate the extractor, and inspect JSON metrics.

Data and models in this example are generated locally. There is no required model
download. The short PPO example trains from scratch; generating expert trajectories
does not automatically enable supervised initialization. Training may take substantial
time on CPU. A short example run is not expected to reproduce the paper's performance.

## Repository layout

```text
Training/
  data/data_gen/  Circuit, graph, and trajectory generation
  model_arch/    Graph neural networks and policy helpers
  zxenv/         ZX environments, actions, masks, and circuit readout
  patch/         Local PyZX behavior patches
  train/         Supervised and PPO training
  evaluate/      Extractor and optimizer evaluation
Documents/       Manuscript and figure sources
notebook.ipynb   Guided examples
```

Generated data, checkpoints, logs, and notebook execution outputs are not required
source artifacts. `.gitignore` excludes common generated files; clear notebook outputs
before committing to keep examples lightweight.

## Citation

If you use ZXRL in your research, please cite our paper:

```bibtex
@misc{chen2026zxrl,
  title = {End-to-End Machine Learning Method of Optimizing Quantum Circuit using {ZX-Calculus}},
  author = {Xue Chen and Tao Zhang and Yadong Wu and Xiaodi Li and Linghui Chen},
  year = {2026},
  eprint = {2612.07437},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.07437}
}
```

## License

Original project software is available under the [MIT License](LICENSE).
Third-party software and any adapted code retain their applicable copyright notices
and licenses. The manuscript and figures in `Documents/` are not licensed by this
software license.

`my_extract_circuit` in `Training/zxenv/extractor.py` is adapted from
[PyZX's `extract_circuit`](https://github.com/zxcalc/pyzx/blob/master/pyzx/extract.py).
The PyZX-derived portions retain their Apache-2.0 licensing and upstream
copyright notice; see [the included license](LICENSES/PyZX-Apache-2.0.txt).
The source file identifies the local modifications.
