# Copyright 2025 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Jungmin Ko et al., 2026:
# - Adapted from FluxTransformer2DModel.forward and FluxAttnProcessor in diffusers
#   (src/diffusers/models/transformers/transformer_flux.py, v0.36.0).
# - Replaced the attention computation with the fused Orthogonal Negative Guidance Triton kernel.

from types import MethodType

import torch
import torch.nn.functional as F
from diffusers.callbacks import PipelineCallback
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from src.kernel import (
    flash_attn_orth_i2t,
    flux_negative_text_attention_forward,
)


def _as_tuple_output(output, return_dict):
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def _attention_qkv_bhnd(attn, hidden_states, encoder_hidden_states=None):
    batch_size = hidden_states.shape[0]
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    inner_dim = key.shape[-1]
    head_dim = inner_dim // attn.heads
    query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)

    if encoder_hidden_states is None:
        return query, key, value

    encoder_query = attn.add_q_proj(encoder_hidden_states)
    encoder_key = attn.add_k_proj(encoder_hidden_states)
    encoder_value = attn.add_v_proj(encoder_hidden_states)
    encoder_query = encoder_query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    encoder_key = encoder_key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    encoder_value = encoder_value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

    if attn.norm_added_q is not None:
        encoder_query = attn.norm_added_q(encoder_query)
    if attn.norm_added_k is not None:
        encoder_key = attn.norm_added_k(encoder_key)

    query = torch.cat([encoder_query, query], dim=2)
    key = torch.cat([encoder_key, key], dim=2)
    value = torch.cat([encoder_value, value], dim=2)
    return query, key, value


def _text_qkv_bhnd(attn, encoder_hidden_states):
    batch_size = encoder_hidden_states.shape[0]
    query = attn.add_q_proj(encoder_hidden_states)
    key = attn.add_k_proj(encoder_hidden_states)
    value = attn.add_v_proj(encoder_hidden_states)
    inner_dim = key.shape[-1]
    head_dim = inner_dim // attn.heads
    query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    if attn.norm_added_q is not None:
        query = attn.norm_added_q(query)
    if attn.norm_added_k is not None:
        key = attn.norm_added_k(key)
    return query, key, value


def _text_kv_bhnd(attn, encoder_hidden_states):
    batch_size = encoder_hidden_states.shape[0]
    key = attn.add_k_proj(encoder_hidden_states)
    value = attn.add_v_proj(encoder_hidden_states)
    inner_dim = key.shape[-1]
    head_dim = inner_dim // attn.heads
    key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    if attn.norm_added_k is not None:
        key = attn.norm_added_k(key)
    return key, value


def _project_joint_attention(attn, attn_output, image_seq_len, text_seq_len):
    batch_size, heads, _, head_dim = attn_output.shape
    hidden_states = attn_output.transpose(1, 2).reshape(batch_size, -1, heads * head_dim)
    hidden_states = hidden_states.to(attn_output.dtype)
    encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
        [text_seq_len, image_seq_len], dim=1
    )
    hidden_states = attn.to_out[0](hidden_states.contiguous())
    hidden_states = attn.to_out[1](hidden_states)
    encoder_hidden_states = attn.to_add_out(encoder_hidden_states.contiguous())
    return hidden_states, encoder_hidden_states


def _project_single_attention(attn_output):
    batch_size, heads, _, head_dim = attn_output.shape
    hidden_states = attn_output.transpose(1, 2).reshape(batch_size, -1, heads * head_dim)
    return hidden_states.to(attn_output.dtype)


def _orth_i2t_text_only_attention(
    query,
    key,
    value,
    negative_query,
    negative_key,
    negative_value,
    *,
    text_seq_len,
    guidance_scale,
    eps,
    use_mega,
):
    return flash_attn_orth_i2t(
        query,
        key,
        value,
        negative_query,
        negative_key,
        negative_value,
        text_seq_len=text_seq_len,
        guidance_scale=guidance_scale,
        eps=eps,
        use_mega=use_mega,
    )


def _joint_block_text_only_suppression(
    block,
    hidden_states,
    encoder_hidden_states,
    negative_encoder_hidden_states,
    temb,
    negative_temb,
    image_rotary_emb,
    *,
    layer_index,
    active_layers,
    guidance_scale,
    use_mega,
    eps,
):
    norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.norm1(hidden_states, emb=temb)
    norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = block.norm1_context(
        encoder_hidden_states, emb=temb
    )
    norm_negative_encoder, s_gate_msa, s_shift_mlp, s_scale_mlp, s_gate_mlp = block.norm1_context(
        negative_encoder_hidden_states, emb=negative_temb
    )

    attn = block.attn
    query, key, value = _attention_qkv_bhnd(attn, norm_hidden_states, norm_encoder_hidden_states)
    negative_query, negative_key, negative_value = _text_qkv_bhnd(
        attn, norm_negative_encoder
    )

    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb)
        key = apply_rotary_emb(key, image_rotary_emb)
        text_rotary_emb = (image_rotary_emb[0][: norm_negative_encoder.shape[1]], image_rotary_emb[1][: norm_negative_encoder.shape[1]])
        negative_query = apply_rotary_emb(negative_query, text_rotary_emb)
        negative_key = apply_rotary_emb(negative_key, text_rotary_emb)

    text_seq_len = encoder_hidden_states.shape[1]
    image_seq_len = hidden_states.shape[1]
    if layer_index in active_layers:
        positive_attn, negative_text_attn = _orth_i2t_text_only_attention(
            query,
            key,
            value,
            negative_query,
            negative_key,
            negative_value,
            text_seq_len=text_seq_len,
            guidance_scale=guidance_scale,
            eps=eps,
            use_mega=use_mega,
        )
    else:
        positive_attn = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        negative_text_attn = flux_negative_text_attention_forward(
            negative_query,
            negative_key,
            negative_value,
            key,
            value,
            text_seq_len=text_seq_len,
            use_mega=use_mega,
        )

    hidden_attn_output, context_attn_output = _project_joint_attention(
        attn, positive_attn, image_seq_len, text_seq_len
    )

    negative_text_attn = _project_single_attention(negative_text_attn)
    negative_text_attn = attn.to_add_out(negative_text_attn.contiguous())

    hidden_states = hidden_states + gate_msa.unsqueeze(1) * hidden_attn_output
    norm_hidden_states = block.norm2(hidden_states)
    norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
    ff_output = block.ff(norm_hidden_states)
    hidden_states = hidden_states + gate_mlp.unsqueeze(1) * ff_output

    encoder_hidden_states = encoder_hidden_states + c_gate_msa.unsqueeze(1) * context_attn_output
    norm_encoder_hidden_states = block.norm2_context(encoder_hidden_states)
    norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
    context_ff_output = block.ff_context(norm_encoder_hidden_states)
    encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output

    negative_encoder_hidden_states = (
        negative_encoder_hidden_states + s_gate_msa.unsqueeze(1) * negative_text_attn
    )
    norm_negative_encoder = block.norm2_context(negative_encoder_hidden_states)
    norm_negative_encoder = norm_negative_encoder * (1 + s_scale_mlp[:, None]) + s_shift_mlp[:, None]
    negative_ff_output = block.ff_context(norm_negative_encoder)
    negative_encoder_hidden_states = (
        negative_encoder_hidden_states + s_gate_mlp.unsqueeze(1) * negative_ff_output
    )

    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        negative_encoder_hidden_states = negative_encoder_hidden_states.clip(-65504, 65504)

    return encoder_hidden_states, hidden_states, negative_encoder_hidden_states


def _single_block_text_only_suppression(
    block,
    hidden_states,
    encoder_hidden_states,
    negative_encoder_hidden_states,
    temb,
    negative_temb,
    image_rotary_emb,
    *,
    layer_index,
    active_layers,
    guidance_scale,
    use_mega,
    eps,
):
    text_seq_len = encoder_hidden_states.shape[1]
    positive_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
    residual = positive_states
    norm_positive, gate = block.norm(positive_states, emb=temb)
    mlp_positive = block.act_mlp(block.proj_mlp(norm_positive))

    negative_residual = negative_encoder_hidden_states
    norm_negative_text, negative_gate = block.norm(
        negative_encoder_hidden_states, emb=negative_temb
    )
    mlp_negative_text = block.act_mlp(block.proj_mlp(norm_negative_text))

    attn = block.attn
    query, key, value = _attention_qkv_bhnd(attn, norm_positive)
    negative_query = attn.to_q(norm_negative_text)
    negative_key = attn.to_k(norm_negative_text)
    negative_value = attn.to_v(norm_negative_text)
    head_dim = negative_key.shape[-1] // attn.heads
    negative_batch = negative_encoder_hidden_states.shape[0]
    negative_query = negative_query.view(negative_batch, -1, attn.heads, head_dim).transpose(1, 2)
    negative_key = negative_key.view(negative_batch, -1, attn.heads, head_dim).transpose(1, 2)
    negative_value = negative_value.view(negative_batch, -1, attn.heads, head_dim).transpose(1, 2)
    if attn.norm_q is not None:
        negative_query = attn.norm_q(negative_query)
    if attn.norm_k is not None:
        negative_key = attn.norm_k(negative_key)

    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb)
        key = apply_rotary_emb(key, image_rotary_emb)
        negative_query = apply_rotary_emb(
            negative_query,
            (image_rotary_emb[0][:text_seq_len], image_rotary_emb[1][:text_seq_len]),
        )
        negative_key = apply_rotary_emb(
            negative_key,
            (image_rotary_emb[0][:text_seq_len], image_rotary_emb[1][:text_seq_len]),
        )

    if layer_index in active_layers:
        positive_attn, negative_text_attn = _orth_i2t_text_only_attention(
            query,
            key,
            value,
            negative_query,
            negative_key,
            negative_value,
            text_seq_len=text_seq_len,
            guidance_scale=guidance_scale,
            eps=eps,
            use_mega=use_mega,
        )
    else:
        positive_attn = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        negative_text_attn = flux_negative_text_attention_forward(
            negative_query,
            negative_key,
            negative_value,
            key,
            value,
            text_seq_len=text_seq_len,
            use_mega=use_mega,
        )

    positive_attn = _project_single_attention(positive_attn)
    negative_text_attn = _project_single_attention(negative_text_attn)

    positive_states = torch.cat([positive_attn, mlp_positive], dim=2)
    positive_states = gate.unsqueeze(1) * block.proj_out(positive_states)
    positive_states = residual + positive_states
    if positive_states.dtype == torch.float16:
        positive_states = positive_states.clip(-65504, 65504)

    negative_states = torch.cat([negative_text_attn, mlp_negative_text], dim=2)
    negative_states = negative_gate.unsqueeze(1) * block.proj_out(negative_states)
    negative_encoder_hidden_states = negative_residual + negative_states
    if negative_encoder_hidden_states.dtype == torch.float16:
        negative_encoder_hidden_states = negative_encoder_hidden_states.clip(-65504, 65504)

    encoder_hidden_states, hidden_states = positive_states[:, :text_seq_len], positive_states[:, text_seq_len:]
    return encoder_hidden_states, hidden_states, negative_encoder_hidden_states  


def flux_text_only_suppression_forward(
    transformer,
    hidden_states,
    encoder_hidden_states=None,
    pooled_projections=None,
    timestep=None,
    img_ids=None,
    txt_ids=None,
    guidance=None,
    joint_attention_kwargs=None,
    controlnet_block_samples=None,
    controlnet_single_block_samples=None,
    return_dict=True,
    controlnet_blocks_repeat=False,
):
    if controlnet_block_samples is not None or controlnet_single_block_samples is not None:
        raise NotImplementedError("Text-only suppression forward does not support ControlNet residuals yet.")
    if controlnet_blocks_repeat:
        raise NotImplementedError("Text-only suppression forward does not support repeated ControlNet blocks yet.")

    negative_encoder_hidden_states = transformer._cs_negative_encoder_hidden_states
    negative_pooled_projections = transformer._cs_negative_pooled_projections
    active_layers = transformer._cs_active_layers
    guidance_scale = transformer._cs_guidance_scale
    use_mega = transformer._cs_use_mega
    eps = transformer._cs_eps

    hidden_states = transformer.x_embedder(hidden_states)
    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000

    temb = (
        transformer.time_text_embed(timestep, pooled_projections)
        if guidance is None
        else transformer.time_text_embed(timestep, guidance, pooled_projections)
    )
    negative_temb = (
        transformer.time_text_embed(timestep, negative_pooled_projections)
        if guidance is None
        else transformer.time_text_embed(timestep, guidance, negative_pooled_projections)
    )

    encoder_hidden_states = transformer.context_embedder(encoder_hidden_states)
    negative_encoder_hidden_states = transformer.context_embedder(negative_encoder_hidden_states)

    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    ids = torch.cat((txt_ids, img_ids), dim=0)
    image_rotary_emb = transformer.pos_embed(ids)

    joint_attention_kwargs = joint_attention_kwargs or {}
    if "ip_adapter_image_embeds" in joint_attention_kwargs:
        raise NotImplementedError("Text-only suppression forward does not support IP-Adapter kwargs yet.")

    for index_block, block in enumerate(transformer.transformer_blocks):
        encoder_hidden_states, hidden_states, negative_encoder_hidden_states = (
            _joint_block_text_only_suppression(
                block,
                hidden_states,
                encoder_hidden_states,
                negative_encoder_hidden_states,
                temb,
                negative_temb,
                image_rotary_emb,
                layer_index=index_block,
                active_layers=active_layers,
                guidance_scale=guidance_scale,
                use_mega=use_mega,
                eps=eps,
            )
        )

    single_offset = len(transformer.transformer_blocks)
    for index_block, block in enumerate(transformer.single_transformer_blocks):
        encoder_hidden_states, hidden_states, negative_encoder_hidden_states = (
            _single_block_text_only_suppression(
                block,
                hidden_states,
                encoder_hidden_states,
                negative_encoder_hidden_states,
                temb,
                negative_temb,
                image_rotary_emb,
                layer_index=single_offset + index_block,
                active_layers=active_layers,
                guidance_scale=guidance_scale,
                use_mega=use_mega,
                eps=eps,
            )
        )

    hidden_states = transformer.norm_out(hidden_states, temb)
    output = transformer.proj_out(hidden_states)
    return _as_tuple_output(output, return_dict)


def enable_flux_orthogonal_negative_guidance(
    transformer,
    *,
    negative_encoder_hidden_states,
    negative_pooled_projections,
    active_layers,
    guidance_scale=4.0,
    use_mega=True,
    eps=1e-12,
):
    if not hasattr(transformer, "_cs_original_forward"):
        transformer._cs_original_forward = transformer.forward
    transformer._cs_negative_encoder_hidden_states = negative_encoder_hidden_states
    transformer._cs_negative_pooled_projections = negative_pooled_projections
    transformer._cs_active_layers = set(active_layers)
    transformer._cs_guidance_scale = guidance_scale
    transformer._cs_use_mega = use_mega
    transformer._cs_eps = eps
    transformer.forward = MethodType(flux_text_only_suppression_forward, transformer)


def disable_flux_orthogonal_negative_guidance(transformer):
    if hasattr(transformer, "_cs_original_forward"):
        transformer.forward = transformer._cs_original_forward
        del transformer._cs_original_forward
    for attr in (
        "_cs_negative_encoder_hidden_states",
        "_cs_negative_pooled_projections",
        "_cs_active_layers",
        "_cs_guidance_scale",
        "_cs_use_mega",
        "_cs_eps",
    ):
        if hasattr(transformer, attr):
            delattr(transformer, attr)


class FluxOrthogonalNegativeGuidanceCallback(PipelineCallback):
    tensor_inputs = []

    def __init__(self, transformer, *, step_from, step_to, enable_kwargs):
        self.transformer = transformer
        self.step_from = step_from
        self.step_to = step_to
        self.enable_kwargs = enable_kwargs

    def callback_fn(self, pipeline, step_index, timestep, callback_kwargs):
        if step_index == self.step_from - 1:
            enable_flux_orthogonal_negative_guidance(self.transformer, **self.enable_kwargs)
        if step_index == self.step_to:
            disable_flux_orthogonal_negative_guidance(self.transformer)
        return callback_kwargs
