import gc
import torch

from src.attn_utils.flux_negative_guidance import FLUXOrthogonalNegativeGuidance
from src.attn_utils.sd3_negative_guidance import SD3OrthogonalNegativeGuidance
from src.attn_utils.callback import CallbackFn
from src.attn_utils.flux_attn_processor import FluxAttnProcessor
from src.attn_utils.sd3_attn_processor import SD3AttnProcessor
from src.attn_utils.attn_controller import AttnCollector


def generate_flux(pipe, prompt, negative_prompt, guidance_scale, seed,
                  step_from=2, num_inference_steps=28):
    with torch.no_grad():
        prompt_embeds, pooled_embeds, _ = pipe.encode_prompt(prompt=prompt, prompt_2=None)
        neg_embeds, neg_pooled, _ = pipe.encode_prompt(prompt=negative_prompt, prompt_2=None)
        prompt_embeds_batch = torch.cat([prompt_embeds, neg_embeds], dim=0)
        pooled_embeds_batch = torch.cat([pooled_embeds, neg_pooled], dim=0)

    generator = [
        torch.Generator("cuda").manual_seed(seed),
        torch.Generator("cuda").manual_seed(seed),
    ]

    text_seq_len = prompt_embeds.shape[1]
    controller = FLUXOrthogonalNegativeGuidance(
        text_seq_len=text_seq_len, guidance_scale=guidance_scale,
    )
    collector = AttnCollector(
        transformer=pipe.transformer,
        controller=controller,
        attn_processor_class=FluxAttnProcessor,
        model_name='flux',
    )

    if step_from == 0:
        collector.register_attention_control()
        callback_step_from = None
    else:
        callback_step_from = step_from - 1

    callback = CallbackFn(step_from=callback_step_from, step_to=num_inference_steps, attn_collector=collector)

    with torch.no_grad():
        images = pipe(
            prompt_embeds=prompt_embeds_batch,
            pooled_prompt_embeds=pooled_embeds_batch,
            generator=generator,
            callback_on_step_end=callback,
            num_inference_steps=num_inference_steps,
        ).images
        collector.restore_orig_attention()

    image = images[0]
    del images, controller, collector, callback
    gc.collect()
    torch.cuda.empty_cache()
    return image


def generate_sd35(pipe, prompt, negative_prompt, guidance_scale, seed,
                  step_from=2, num_inference_steps=28):
    with torch.no_grad():
        prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(prompt, None, None)
        neg_embeds, _, neg_pooled, _ = pipe.encode_prompt(negative_prompt, None, None)
        prompt_embeds_batch = torch.cat([prompt_embeds, neg_embeds], dim=0)
        pooled_embeds_batch = torch.cat([pooled_embeds, neg_pooled], dim=0)

    generator = [
        torch.Generator("cuda").manual_seed(seed),
        torch.Generator("cuda").manual_seed(seed),
    ]

    # Use actual tokenized lengths (input_tokens mode)
    pos_clip_indices = list(range(len(pipe.tokenizer(prompt).input_ids)))
    pos_t5_indices = list(range(len(pipe.tokenizer_3(prompt).input_ids)))
    neg_clip_indices = list(range(len(pipe.tokenizer(negative_prompt).input_ids)))
    neg_t5_indices = list(range(len(pipe.tokenizer_3(negative_prompt).input_ids)))

    text_seq_len = prompt_embeds.shape[1]          # clip + t5 tokens
    clip_len = pipe.tokenizer.model_max_length     # clip context length (offset for t5)
    controller = SD3OrthogonalNegativeGuidance(
        text_seq_len=text_seq_len,
        clip_len=clip_len,
        positive_prompt_clip_index_list=pos_clip_indices,
        positive_prompt_t5_index_list=pos_t5_indices,
        negative_prompt_clip_index_list=neg_clip_indices,
        negative_prompt_t5_index_list=neg_t5_indices,
        guidance_scale=guidance_scale,
    )
    collector = AttnCollector(
        transformer=pipe.transformer,
        controller=controller,
        attn_processor_class=SD3AttnProcessor,
        model_name='sd3',
    )

    if step_from == 0:
        collector.register_attention_control()
        callback_step_from = None
    else:
        callback_step_from = step_from - 1

    callback = CallbackFn(step_from=callback_step_from, step_to=num_inference_steps, attn_collector=collector)

    with torch.no_grad():
        images = pipe(
            prompt_embeds=prompt_embeds_batch,
            pooled_prompt_embeds=pooled_embeds_batch,
            generator=generator,
            callback_on_step_end=callback,
            num_inference_steps=num_inference_steps,
        ).images
        collector.restore_orig_attention()

    image = images[0]
    del images, controller, collector, callback
    gc.collect()
    torch.cuda.empty_cache()
    return image
