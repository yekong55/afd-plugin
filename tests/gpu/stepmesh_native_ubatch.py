# SPDX-License-Identifier: Apache-2.0
"""Test-only vLLM 0.34 DSA and per-ubatch storage adapters. No MoE math changes."""

import os


def prepare_native():
    import torch

    count = int(os.getenv("GLM_NATIVE_UBATCHES", "1"))
    if count > 1:
        from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner

        from afd_plugin.compat.patches.gpu_deepseek_v32_dbo import (
            install_per_ubatch_topk_indices,
            use_dsa_indexer_sm_budget,
        )

        init = UBatchRunner.__init__

        def initialize(self, *args, **kwargs):
            init(self, *args, **kwargs)
            self._test_budget = use_dsa_indexer_sm_budget(self)
            self._test_budget.__enter__()

        UBatchRunner.__init__ = initialize
        if count > 2:
            from vllm.model_executor.layers.fused_moe.prepare_finalize import deepep_ht
            from vllm.v1.worker import gpu_worker

            workspace = gpu_worker.init_workspace_manager
            ht_init = deepep_ht.DeepEPHTPrepareAndFinalize.__init__

            def allocate(device, slots, *args, **kwargs):
                return workspace(device, count, *args, **kwargs)

            def init_ht(self, *args, **kwargs):
                ht_init(self, *args, **kwargs)
                self.handles = [None] * count

            gpu_worker.init_workspace_manager = allocate
            deepep_ht.DeepEPHTPrepareAndFinalize.__init__ = init_ht
            from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
                SharedExperts,
            )

            shared_init = SharedExperts.__init__

            def init_shared(self, *args, **kwargs):
                shared_init(self, *args, **kwargs)
                self.enable_dbo = True
                self._output = [None] * count
                if self._stream is not None:
                    self._input_ready_event = [torch.cuda.Event() for _ in range(count)]
                    self._output_ready_event = [
                        torch.cuda.Event() for _ in range(count)
                    ]

            SharedExperts.__init__ = init_shared
        return lambda model: install_per_ubatch_topk_indices(model, count)
    return None
