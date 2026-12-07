import os

import torch
from diffusers import FluxPipeline

from src.generate import generate_flux

# ──────────────────────────── Settings ────────────────────────────
device = "cuda:0"
prompt = "A bathroom"
negative_prompt = "bathtub"
guidance_scale = 2.0
seed = 42
output_dir = "outputs/flux_schnell"
# ──────────────────────────────────────────────────────────────────

os.makedirs(output_dir, exist_ok=True)
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16
).to(device)

image = generate_flux(
    pipe, prompt, negative_prompt, guidance_scale, seed,
    step_from=0, step_to=4, num_inference_steps=4,
)

output_path = os.path.join(output_dir, f"{prompt}__neg_{negative_prompt}_seed{seed}.png")
image.save(output_path)
print(f"Saved: {output_path}")
