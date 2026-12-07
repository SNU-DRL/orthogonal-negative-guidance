<div align="center">

# Orthogonal Negative Guidance in Attention Feature Space for Text-to-Image Generation

**AAAI 2027**

Jungmin Ko, Jungwon Park, Jimyeong Kim, Changin Choi, Wonseok Lee, Wonjong Rhee

[![arXiv](https://img.shields.io/badge/arXiv-2605.29390-b31b1b.svg)](https://arxiv.org/abs/2605.29390)

</div>

<p align="center">
  <img src="assets/figure1.png" width="100%">
</p>
<p align="center">
  <em>Concept suppression, multi-concept suppression, and controllable suppression strength with Orthogonal Negative Guidance.
  Black text: prompt. Red text: negative prompt (the concept to suppress).</em>
</p>

## Overview

Orthogonal Negative Guidance is a training-free method for explicit concept suppression in
MM-DiT-based text-to-image models (FLUX, SD3.5). It operates in the attention feature space:

- In each MM-DiT block, we compute the image-to-text attention output under the positive and the negative prompt.
- The negative branch reuses the image-side features of the positive branch, so the two signals are spatially aligned.
- We subtract only the component of the negative signal that is orthogonal to the positive output,
  scaled by `guidance_scale`, from denoising step `step_from` onward.

This suppresses information specific to the unwanted concept while preserving the semantics requested by the prompt.
The same mechanism supports multi-concept suppression and controllable suppression strength.

The repository contains:

- **`reference/`** — a reference PyTorch implementation that directly follows the method described in the paper
  (FLUX-dev, FLUX-schnell, SD3.5 Large).
- **`triton/`** — optimized Triton kernels used for efficient inference (FLUX-dev, FLUX-schnell).
- **`benchmark/`** — DCS-Bench, the concept suppression benchmark used in the paper.

## Installation

```bash
git clone https://github.com/SNU-DRL/orthogonal-negative-guidance.git
cd orthogonal-negative-guidance
conda create -n ong python=3.10 -y
conda activate ong
pip install -r requirements.txt
```

## Quick Start

Reference implementation:

```bash
cd reference
python flux_dev.py        # or: flux_schnell.py / sd35.py
```

Triton (optimized):

```bash
cd triton
python flux_dev.py        # or: flux_schnell.py
```

Edit the configuration block at the top of each script to set `prompt`, `negative_prompt` (the concept to suppress),
`guidance_scale`, and `seed`. Images are saved to `outputs/<model>/` inside the directory you run the script from
(e.g., `reference/outputs/flux_dev/`).

To suppress multiple concepts, list them in `negative_prompt` separated by commas (e.g., `"sofa, coffee table"`).
Increase or decrease `guidance_scale` to adjust the suppression strength.

### Recommended settings

| Model | Steps | `guidance_scale` | `step_from` |
|---|---|---|---|
| FLUX-dev | 28 | 4.0 | 2 |
| FLUX-schnell | 4 | 2.0 | 0 |
| Stable Diffusion 3.5 Large | 28 | 2.0 | 0 |

These are the defaults used by the example scripts.

## DCS-Bench

We release the **Diverse Concept Suppression Benchmark (DCS-Bench)** in [`benchmark/dcs_bench.json`](benchmark/dcs_bench.json):
200 pairs of a prompt and a suppression target across six categories.
See [`benchmark/README.md`](benchmark/README.md) for details.

## Citation

```bibtex
@misc{ko2026orthogonalnegativeguidanceattention,
      title={Orthogonal Negative Guidance in Attention Feature Space for Text-to-Image Generation},
      author={Jungmin Ko and Jungwon Park and Jimyeong Kim and Changin Choi and Wonseok Lee and Wonjong Rhee},
      year={2026},
      eprint={2605.29390},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.29390},
}
```

## Acknowledgements

This code builds on [diffusers](https://github.com/huggingface/diffusers) and the Triton implementation in
[flash-attention](https://github.com/Dao-AILab/flash-attention).

## License

This project is released under the [Apache License 2.0](LICENSE).

- The attention processors and the FLUX transformer forward are adapted from
  [diffusers](https://github.com/huggingface/diffusers) (Apache-2.0).
- `triton/src/kernel.py` is adapted from the Triton implementation in
  [flash-attention](https://github.com/Dao-AILab/flash-attention) and remains under the
  BSD 3-Clause License ([third_party/flash-attention-LICENSE](third_party/flash-attention-LICENSE)).

The pretrained models are subject to their own licenses: FLUX.1-dev is released under a non-commercial license, and
Stable Diffusion 3.5 Large under the Stability AI Community License.
