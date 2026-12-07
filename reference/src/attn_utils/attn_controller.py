import abc
import torch
import torch.nn.functional as F


class AttentionControl(abc.ABC):
    def __init__(self, model_name='flux'):
        self.model_name = model_name
        self.cur_step = 0
        self.num_att_layers = -1
        self.cur_att_layer = 0

    @property
    def num_uncond_att_layers(self):
        return 0

    @abc.abstractmethod
    def forward(self, q, k, v, place_in_transformer: str):
        raise NotImplementedError

    @torch.no_grad()
    def __call__(self, q, k, v, place_in_transformer: str):
        if self.cur_att_layer >= self.num_uncond_att_layers:
            hs = self.forward(q, k, v, place_in_transformer)
        self.cur_att_layer += 1
        if self.cur_att_layer == self.num_att_layers + self.num_uncond_att_layers:
            self.cur_att_layer = 0
            self.cur_step += 1
        return hs

    def reset(self):
        self.cur_step = 0
        self.cur_att_layer = 0


class AttnCollector:
    def __init__(self, transformer, controller, attn_processor_class, model_name='flux'):
        self.transformer = transformer
        self.controller = controller
        self.attn_processor_class = attn_processor_class
        self.model_name = model_name

    def restore_orig_attention(self):
        attn_procs = {}
        for name in self.transformer.attn_processors.keys():
            attn_procs[name] = self.attn_processor_class(
                controller=None, place_in_transformer='',
            )
        self.transformer.set_attn_processor(attn_procs)
        self.controller.num_att_layers = 0

    def register_attention_control(self):
        attn_procs = {}
        count = 0
        for i, (name, _) in enumerate(self.transformer.attn_processors.items()):
            place = f'single_{i}' if 'single' in name else f'joint_{i}'
            count += 1
            attn_procs[name] = self.attn_processor_class(
                controller=self.controller, place_in_transformer=place,
            )
        self.transformer.set_attn_processor(attn_procs)
        self.controller.num_att_layers = count
