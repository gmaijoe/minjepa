# minJEPA

A JEPA (Joint-Embedding Predictive Architecture) in one small file of PyTorch, in the spirit of
Karpathy's [minGPT](https://github.com/karpathy/minGPT): small enough to read in one sitting.

It follows [I-JEPA](https://arxiv.org/abs/2301.08243) (Assran et al., 2023): a context encoder sees part
of an image, a predictor guesses the *features* (not the pixels) of the hidden parts, and a target
encoder that is a slow moving-average copy of the context encoder supplies the answers. No labels,
no pixel reconstruction, no negative pairs.

## Run

```
pip install torch torchvision
python minjepa.py
```

CIFAR-10 (about 170 MB) downloads itself into `data/`. It uses CUDA, Apple's MPS or the CPU, whichever
is there. At the end it saves the trained encoder to `minjepa.pt`.

## Result

30 epochs on an NVIDIA Jetson Orin Nano took about 44 minutes. The test is a linear probe: freeze the
encoder and train only a linear classifier on its averaged features to name CIFAR-10's ten classes.

| Encoder | Linear probe accuracy |
|---|---|
| Untrained (random weights) | 42.0% |
| After 30 epochs of JEPA, no labels | 57.2% |

The log is in [`train.log`](train.log). The "feature spread" column is a collapse check: if it fell
towards zero, every image would map to the same features.

This is a model to understand, not to use: a supervised network gets over 90% on CIFAR-10, and the
real I-JEPA is far bigger and trains far longer.

## Jetson (JetPack 6) notes

PyPI's `torch` wheels are built for newer CUDA drivers and fail on JetPack 6 ("driver too old"). Use
NVIDIA's JetPack 6 / CUDA 12.6 wheels from <https://pypi.jetson-ai-lab.io/jp6/cu126> (torch 2.11.0,
torchvision 0.26.0 for Python 3.10), add `nvidia-cudss-cu12<0.6`, and do not install PyPI's
`nvidia-cublas-cu12` (it shadows the system cuBLAS and fails with `CUBLAS_STATUS_ALLOC_FAILED`).
`run.sh` sets the library path and runs the script from a virtual environment in `.venv`.

## Read more

- Blog post: https://gavinmai.com/1797273693304-minjepa
- LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022)
- Bardes et al., [V-JEPA](https://arxiv.org/abs/2404.08471) (2024)

## License

MIT
