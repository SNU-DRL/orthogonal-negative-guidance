import os
import torch
from diffusers import StableDiffusion3Pipeline
from src.generate import generate_sd35

# ──────────────────────────── Settings ────────────────────────────
device = "cuda:0"
prompt = "A bathroom"
negative_prompt = "bathtub"
guidance_scale = 2.0
seed = 42
output_dir = "outputs/sd35"
# ──────────────────────────────────────────────────────────────────

os.makedirs(output_dir, exist_ok=True)
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large", torch_dtype=torch.bfloat16
).to(device)

image = generate_sd35(pipe, prompt, negative_prompt, guidance_scale, seed,
                      step_from=0)

output_path = os.path.join(output_dir, f"{prompt}__neg_{negative_prompt}_seed{seed}.png")
image.save(output_path)
print(f"Saved: {output_path}")
