import gc

import torch

from src.suppression import (
    FluxOrthogonalNegativeGuidanceCallback,
    disable_flux_orthogonal_negative_guidance,
    enable_flux_orthogonal_negative_guidance,
)


def generate_flux(
    pipe,
    prompt,
    negative_prompt,
    guidance_scale = 0,
    seed=42,
    *,
    step_from=2,
    step_to=27,
    num_inference_steps=28,
    active_layers=None,
):
    """Generate one FLUX image with flash-attention-fused orthogonal negative guidance.

    The concept specified by ``negative_prompt`` is suppressed by subtracting the
    component of the negative attention features that is orthogonal to the positive
    attention features. The suppression operation is fused directly into a custom Triton
    FlashAttention kernel (see ``kernel.py``).

    Args:
        pipe: A loaded ``diffusers.FluxPipeline``.
        prompt: The positive generation prompt.
        negative_prompt: The concept to suppress.
        guidance_scale: Guidance scale for orthogonal negative guidance.
        seed: RNG seed.
        step_from, step_to: Inclusive diffusion-step range in which suppression is active.
        num_inference_steps: Total number of denoising steps.
        active_layers: Transformer blocks (joint + single) where suppression is applied.
            ``None`` applies suppression to every block (determined automatically
            from the model, independent of the FLUX variant).

    Returns:
        A generated PIL image.
    """
    device = pipe.transformer.device

    if active_layers is None:
        n_blocks = (
            len(pipe.transformer.transformer_blocks)
            + len(pipe.transformer.single_transformer_blocks)
        )
        active_layers = range(n_blocks)

    with torch.inference_mode():
        prompt_embeds, pooled, _ = pipe.encode_prompt(prompt=prompt, prompt_2=None)
        neg_embeds, neg_pooled, _ = pipe.encode_prompt(prompt=negative_prompt, prompt_2=None)

    enable_kwargs = {
        "negative_encoder_hidden_states": neg_embeds,
        "negative_pooled_projections": neg_pooled,
        "active_layers": list(active_layers),
        "guidance_scale": guidance_scale,
        "use_mega": True,
    }

    callback = FluxOrthogonalNegativeGuidanceCallback(
        pipe.transformer,
        step_from=step_from,
        step_to=step_to,
        enable_kwargs=enable_kwargs,
    )

    generator = torch.Generator(device=device).manual_seed(seed)

    # step_from == 0 means "suppress from the very first step": the callback
    # only fires at step ends, so enable up-front in that case.
    if step_from == 0:
        enable_flux_orthogonal_negative_guidance(pipe.transformer, **enable_kwargs)

    try:
        with torch.inference_mode():
            result = pipe(
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled,
                generator=generator,
                num_inference_steps=num_inference_steps,
                output_type="pil",
                callback_on_step_end=callback,
            )
    finally:
        disable_flux_orthogonal_negative_guidance(pipe.transformer)

    image = result.images[0]

    del result
    gc.collect()
    torch.cuda.empty_cache()
    return image
