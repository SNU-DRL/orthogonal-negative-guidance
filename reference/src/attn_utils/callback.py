from diffusers.callbacks import PipelineCallback


class CallbackFn(PipelineCallback):
    tensor_inputs = []

    def __init__(self, step_from, step_to, attn_collector):
        self.step_from = step_from
        self.step_to = step_to
        self.attn_collector = attn_collector

    def callback_fn(self, pipeline, step_index, timestep, callback_kwargs):
        if self.step_from is not None:
            if step_index == self.step_from:
                self.attn_collector.register_attention_control()
        if step_index == self.step_to:
            self.attn_collector.restore_orig_attention()
        return callback_kwargs
