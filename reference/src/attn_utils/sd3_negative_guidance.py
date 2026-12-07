import torch
import torch.nn.functional as F
from src.attn_utils.attn_controller import AttentionControl


class SD3OrthogonalNegativeGuidance(AttentionControl):
    """Orthogonal Negative Guidance for SD3.5 MM-DiT joint attention.

    This class applies the same guidance rule as the FLUX implementation,
    adapted to SD3.5's image-first joint sequence layout:
        [image, CLIP text, T5 text].

    In this pipeline, classifier-free guidance expands the positive and negative
    prompt pair into four branches. Branches 0 and 1 are unconditional, while
    branches 2 and 3 are the positive and negative conditional branches,
    respectively. The attention processor makes the two conditional branches
    share the same image features while retaining their own text features.
    For the image-token rows, the method extracts the image-to-text attention

    outputs
        o_b = Z_I2T^+ : i2t output driven by P+  (features to preserve)
        o_n = Z_I2T^- : i2t output driven by P-  (features to suppress)

    and modifies the positive branch according to Eq. 9:
        Z_I2T^+_hat = Z_I2T^+ - alpha * (Z_I2T^- - proj_{Z_I2T^+}(Z_I2T^-)).

    The projection is computed along the hidden dimension independently for
    each image token and attention head.
    """

    def __init__(
        self,
        text_seq_len,
        clip_len,
        positive_prompt_clip_index_list=None,
        positive_prompt_t5_index_list=None,
        negative_prompt_clip_index_list=None,
        negative_prompt_t5_index_list=None,
        layer_list=None,
        guidance_scale=4,
    ):
        super().__init__(model_name='sd3')
        # SD3.5 arranges the joint sequence as [image, CLIP text, T5 text].
        self.text_seq_len = text_seq_len
        self.clip_len = clip_len
        t5_len = text_seq_len - clip_len

        self.layer_list = set(layer_list) if layer_list is not None else None
        self.guidance_scale = guidance_scale
        self.eps = 1e-12

        # Use all text tokens unless explicit token subsets are provided.
        self.positive_prompt_clip = (
            positive_prompt_clip_index_list if positive_prompt_clip_index_list is not None else list(range(clip_len))
        )
        self.positive_prompt_t5 = (
            positive_prompt_t5_index_list if positive_prompt_t5_index_list is not None else list(range(t5_len))
        )
        self.negative_prompt_clip = (
            negative_prompt_clip_index_list if negative_prompt_clip_index_list is not None else list(range(clip_len))
        )
        self.negative_prompt_t5 = (
            negative_prompt_t5_index_list if negative_prompt_t5_index_list is not None else list(range(t5_len))
        )
        self._index_cache = {}

    def _abs_indices(self, image_seq_len, clip_list, t5_list):
        return torch.cat([
            torch.tensor([image_seq_len + c for c in clip_list]),
            torch.tensor([image_seq_len + self.clip_len + t for t in t5_list]),
        ])

    def forward(self, q, k, v, place_in_transformer: str):
        pos_empty = not self.positive_prompt_clip and not self.positive_prompt_t5
        neg_empty = not self.negative_prompt_clip and not self.negative_prompt_t5
        if pos_empty or neg_empty:
            return F.scaled_dot_product_attention(q, k, v)

        layer_index = int(place_in_transformer.split('_')[-1])
        if self.layer_list is not None and layer_index not in self.layer_list:
            return F.scaled_dot_product_attention(q, k, v)

        # Image tokens occupy the prefix, followed by CLIP and T5 text tokens.
        image_seq_len = q.shape[2] - self.text_seq_len
        if image_seq_len not in self._index_cache:
            self._index_cache[image_seq_len] = (
                self._abs_indices(image_seq_len, self.positive_prompt_clip, self.positive_prompt_t5),
                self._abs_indices(image_seq_len, self.negative_prompt_clip, self.negative_prompt_t5),
            )
        positive_index, negative_index = self._index_cache[image_seq_len]

        # Branch 2 is the positive conditional branch, and branch 3 is the
        # negative conditional branch.
        q_batch = q[2:4]
        k_batch = k[2:4]
        scale = q.size(-1) ** -0.5

        attn_probs = F.softmax(torch.matmul(q_batch, k_batch.transpose(-2, -1)) * scale, dim=-1)

        # Image-to-text weights: image rows (:image_seq_len) over selected text columns.
        ca_pos = attn_probs[0, :, :image_seq_len, positive_index]
        ca_neg = attn_probs[1, :, :image_seq_len, negative_index]

        V_pos = v[2, :, positive_index]
        V_neg = v[3, :, negative_index]

        # I2T attention outputs (per head, per image token):
        o_b = torch.einsum('hnk,hkd->hnd', ca_pos, V_pos)   # Z_I2T^+  (preserve)
        o_n = torch.einsum('hnk,hkd->hnd', ca_neg, V_neg)     # Z_I2T^-  (suppress)

        # proj_{Z_I2T^+}(Z_I2T^-) = (<o_n, o_b> / ||o_b||^2) * o_b, along the hidden dim
        eB_norm_sq = (o_b * o_b).sum(dim=-1, keepdim=True) + self.eps
        projection_coeff = (o_n * o_b).sum(dim=-1, keepdim=True) / eB_norm_sq
        projection = projection_coeff * o_b
        o_n_orth = o_n - projection

        # Eq. 9:
        final_output = F.scaled_dot_product_attention(q, k, v)
        final_output[2:3, :, :image_seq_len] -= self.guidance_scale * o_n_orth.unsqueeze(0)

        return final_output
