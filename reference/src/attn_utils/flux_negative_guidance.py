import torch
import torch.nn.functional as F
from src.attn_utils.attn_controller import AttentionControl


class FLUXOrthogonalNegativeGuidance(AttentionControl):
    """Orthogonal Negative Guidance for FLUX (joint MM-DiT attention).

    The batch holds two branches that share the same image tokens but carry
    different text: [0] the positive prompt P+, [1] the negative prompt P-
    (the concept to suppress). We isolate each branch's image-to-text attention
    output -- the image tokens attending over text tokens only:

        o_b = Z_I2T^+ : i2t output driven by P+  (features to preserve)
        o_n = Z_I2T^- : i2t output driven by P-  (features to suppress)

    Guidance is then applied to the positive branch's i2t output (paper Eq. 9):

        Z_I2T^+_hat = Z_I2T^+ - alpha * ( Z_I2T^- - proj_{Z_I2T^+}(Z_I2T^-) )

    i.e. we subtract only the component of Z_I2T^- orthogonal to Z_I2T^+ -- the
    information specific to the unwanted concept that is not already explained
    by the prompt -- scaled by the guidance scale alpha (`guidance_scale`).
    The projection is taken along the hidden dimension, independently per token
    and per head. Image-to-image (Z_I2I^+) and the text rows are left unchanged,
    and the negative branch is not modified.
    """

    def __init__(
        self,
        text_seq_len,
        positive_prompt_index_list=None,
        negative_prompt_index_list=None,
        layer_list=None,
        guidance_scale=4,
    ):
        super().__init__(model_name='flux')

        self.text_seq_len = text_seq_len
        # layer_list=None applies suppression at every layer.
        self.layer_list = set(layer_list) if layer_list is not None else None
        # index lists default to all text tokens.
        self.positive_prompt_index_list = (
            positive_prompt_index_list if positive_prompt_index_list is not None else list(range(text_seq_len))
        )
        self.negative_prompt_index_list = (
            negative_prompt_index_list if negative_prompt_index_list is not None else list(range(text_seq_len))
        )
        self.guidance_scale = guidance_scale
        self.eps = 1e-12

    def forward(self, q, k, v, place_in_transformer: str):
        if not self.positive_prompt_index_list or not self.negative_prompt_index_list:
            return F.scaled_dot_product_attention(q, k, v)

        layer_index = int(place_in_transformer.split('_')[-1])
        if self.layer_list is not None and layer_index not in self.layer_list:
            return F.scaled_dot_product_attention(q, k, v)

        # Standard joint attention. `output` is for both branches
        # text tokens occupy [:text_seq_len].
        text_seq_len = self.text_seq_len
        scale = q.size(-1) ** -0.5
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, v)

        attn_probs_pos = attn_probs[:1]       # positive branch P+
        attn_probs_negative = attn_probs[1:]   # negative branch P-

        # Image-to-text attention weights: image-token rows (text_seq_len:) over
        # the selected text-token columns, for each branch.
        ca_pos = attn_probs_pos[0, :, text_seq_len:, self.positive_prompt_index_list]
        ca_neg = attn_probs_negative[0, :, text_seq_len:, self.negative_prompt_index_list]

        V_pos = v[0, :, self.positive_prompt_index_list]
        V_neg = v[1, :, self.negative_prompt_index_list]

        # I2T attention outputs (per head, per image token):
        o_b = torch.einsum('hnk,hkd->hnd', ca_pos, V_pos)   # Z_I2T^+  (preserve)
        o_n = torch.einsum('hnk,hkd->hnd', ca_neg, V_neg)     # Z_I2T^-  (suppress)

        # proj_{Z_I2T^+}(Z_I2T^-) = (<o_n, o_b> / ||o_b||^2) * o_b, along the hidden dim
        eB_norm_sq = (o_b * o_b).sum(dim=-1, keepdim=True) + self.eps
        projection_coeff = (o_n * o_b).sum(dim=-1, keepdim=True) / eB_norm_sq
        projection = projection_coeff * o_b
        o_n_orth = o_n - projection

        # Eq. 9:
        output[0, :, text_seq_len:] -= self.guidance_scale * o_n_orth

        return output
