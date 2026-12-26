# afd-plugin 架构与接入指南

基于 [vllm-project/afd-plugin · 7825a29](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057)（2026-12-22），对应 [vLLM 0.34.0](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/docs/installation.md)。下文用 A 表示 Attention 端，F 表示 FFN 端。按这个提交的代码梳理，未运行 GPU / NPU 推理。示例中的 `Acme` 是待实现的占位名。

**先确定什么需要改变。** 同一种 MoE 模型可以按不同的边界拆分。先把每层计算归属和跨端张量写清楚，再确定要改哪一层。

| 需求 | 首选改动位置 | 判断依据 |
|---|---|---|
| 新增模型家族 | [模型适配器](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models) 与注册、校验 | 现有协议能携带所需张量，F 能按既有顺序计算 |
| 给 DeepEP M2N 更换通信库 | [M2NTransport](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/gpu/deepep_m2n/transport.py) | 仍是相同的路由、分发、回收和微批语义 |
| 引入新通信协议或设备后端 | [Connector](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/base.py) 和相应 Runner | 拓扑、消息内容、驱动方式或资源生命周期发生变化 |
| 改成独立 F 服务 | [ffn_faas](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/ffn_faas) 的平台适配 | 单独检查模型加载、后端选择和启动限制 |

## 1. 从启动到一次前向计算

![插件注册、A/F 角色、同步控制消息与双向数据流](afd-architecture.png)

### 启动时

1. vLLM 通过 [general plugin 入口](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/pyproject.toml#L50) 调用 [register_afd()](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/__init__.py#L181)，安装兼容补丁并把 `AFD` 前缀别名注册到 `ModelRegistry`。原生架构名仍供普通 vLLM 使用。
2. 常规 Worker 部署在两端使用 `VLLM_USE_V2_MODEL_RUNNER=1`。`--additional-config` 下的 `afd` 决定角色、connector 和拓扑。省略 `afd` 可禁用 AFD。自动选择 Worker 的逻辑见 [config_validation.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/compat/patches/config_validation.py)。
3. [get_afd_model_config()](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/model_utils.py#L68) 复制配置并选择角色所用的架构别名。[AFDConnectorFactory](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/factory.py) 延迟加载后端，根据 DP、PCP、TP 坐标解析 `role_rank`。每个进程各持有本端实例，模型通过 forward context 借用它。
4. F 可由 Worker 驱动，也可在受支持的组合中独立部署。该版本的 [GPU 独立服务](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/docs/gpu/STANDALONE_FFN_SERVICE.md) 使用 DeepEP M2N，[NPU 独立服务](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/docs/npu/STANDALONE_FFN_SERVICE.md) 面向特定 DeepSeek-V4 Flash + Async CAM 配置。两套入口的支持范围要分别核对。

### 运行时

请求只交给 A。A 负责请求调度、KV cache、Attention、采样和响应。F 按收到的任务执行计算，不单独调度用户请求。以下是同步路径的逻辑时序，忽略多流重叠和图回放。控制消息描述一步中的多个 stage，张量按远端层与 stage 交换。

```mermaid
sequenceDiagram
    participant U as 客户端
    participant A as A · Worker / Runner
    participant M as A · 模型与远端代理
    participant C as 两端 Connector
    participant F as F · 执行循环
    U->>A: 发送请求
    A->>A: 准备 token、KV cache 和 forward context
    A->>C: send_dp_metadata_list
    C->>F: recv_dp_metadata_list
    F->>F: 更新本地缓冲区与 stage 信息
    A->>M: 执行模型
    loop 每个需要远端计算的层和 stage
        M->>C: send_attn_output
        C->>F: recv_attn_output 得到 payload 和 context
        F->>F: 执行完整 FFN 或本地专家
        F->>C: send_ffn_output 沿用 context
        C->>M: recv_ffn_output 返回张量
        M->>M: 按原模型合并分支，进入后续层
    end
    M->>A: 最终隐藏状态
    A->>U: 采样并返回结果
```

[Attention Runner](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/v1/worker/attention_model_runner_v2.py) 通过 [forward_context.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/forward_context.py) 提供当前分段、token 布局与 connector。[GPU FFN Runner](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/v1/worker/ffn_model_runner.py#L278-L345) 按层和 stage 消费工作。Async CAM 系列跳过上述同步 DP 控制面，由专用的 [NPU Runner](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/v1/worker/npu) 和后端接收逻辑驱动。

### 先区分 gate、top-k 和专家计算

gate 产生每个专家的分数，top-k 选出专家及其权重。`compute_gate_on_attention=true` 只说明 gate 在 A，仍需检查谁做 top-k、谁合并结果。

| GPU 实例 | A 做什么 | 跨端数据的逻辑含义 | F 做什么 |
|---|---|---|---|
| Qwen3 MoE + NCCL P2P | Attention、归一化、残差 | 隐藏状态 → 完整 FFN 输出 | 运行原生 MLP 或 MoE，包括 gate 和 top-k |
| DeepSeek-V2 + P2P，A 算 gate | 保留 dense 层，在 MoE 层算 gate | 隐藏状态和 router logits → 专家计算结果 | 根据 logits 选专家并执行 |
| Qwen3 MoE + DeepEP M2N | gate、top-k、按路由分发 | 路由后的行 → 回传并按 token 合并 | 只执行本地 routed experts |

依据见 [Qwen3 的切分实现](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/qwen3_moe.py#L95-L137)、[DeepSeek-V2 的切分实现](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/deepseek_v2.py#L330-L443) 和 [路由接口](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/model_utils.py#L181-L230)。当前 Qwen3 MoE 的 M2N 路径要求所有层都是 MoE 且无共享专家。该限制不能外推到其他模型。

## 2. 新增 connector

### 2.1 只有 M2N 传输库变化时

保留 `DeepEPM2NAFDConnector`。在 [deepep_m2n/](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/gpu/deepep_m2n) 下参照 `afdep_comm.py` 或 `nixl_afd.py` 实现 `M2NTransport.build_lanes()`。每个在途微批对应一条 lane，A 实现 `source_dispatch/source_collect`，F 实现 `worker_receive/worker_reply`。明确接收结果布局、回传句柄和关闭流程。在 [transport.py 的 TRANSPORTS](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/gpu/deepep_m2n/transport.py#L32-L49) 加入延迟加载映射，检查 [connector.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/gpu/deepep_m2n/connector.py#L276) 的参数限制，通过 `connector_extra_config.transport` 选择后端。测试不同 lane 不串批、空接收、回收后 token 顺序以及超时退出。

### 2.2 新协议的实现顺序

**第一步，确定协议和基类。** 在 `afd_plugin/connectors/gpu/` 或 `npu/` 中开发。明确 A/F 数量、角色 rank 到通信 rank 的映射、每一层的消息顺序、激活 dtype、路由字段、padding、最大容量和退出方式。工厂传入的 `role_rank` 已由 [topology.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/distributed/topology.py#L61) 解析，后端负责映射到自己的通信域。

| 参考实现 | 适合的计算边界 | 特别注意 |
|---|---|---|
| [P2pNcclAFDConnector](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/gpu/p2p.py) | GPU 同步，传隐藏状态，部分模型可传 logits | `AFDConnectorBase`，现有 P2P 要求 A 数量 ≥ F 数量 |
| [DeepEPM2NAFDConnector](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/gpu/deepep_m2n/connector.py) | GPU 同步，A 路由，F 执行本地专家 | `AFDRoutedExpertsConnector`，F TP=1，专家并行 |
| [CAMP2pAFDConnector](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/npu/camp2p/connector.py) | NPU 同步 | 后端状态、量化和 gate 位置按模型校验 |
| [CAMAsyncAFDConnector](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/npu/async_cam.py) / [CAMAsyncMegaAFDConnector](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/npu/async_mega/connector.py) | NPU 异步 | `async_dp=true`，有专门的接收循环、启动与退出协议 |

**第二步，实现 [base.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/base.py#L82) 的生命周期和数据接口。** 构造函数沿用 `(rank, local_rank, vllm_config, afd_config, role_rank)`，调用父类。`parse_extra_config()` 返回不可变的 `ConnectorExtraInfo` 子类实例，拒绝未知字段。把通信资源创建放在 `init_afd_connector()`，用 `is_initialized` 报告状态，`close()` 释放自有资源。

| 调用方 | 方法 | 要保持的约定 |
|---|---|---|
| A 发 | `send_attn_output(hidden_states, context, **kwargs)` | 明确每个可选张量的行数、dtype 和顺序 |
| F 收 | `recv_attn_output(ubatch_idx, **kwargs)` | 返回 `AFDA2FTransferPayload`，包含隐藏状态和本次 context |
| F 发 | `send_ffn_output(ffn_output, context, **kwargs)` | 传回对应接收操作的 context，保留后端句柄 |
| A 收 | `recv_ffn_output(ref_tensor, ubatch_idx, **kwargs)` | 返回模型可继续使用的 Tensor，保证 token 布局和缓冲区寿命 |

[metadata.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/metadata.py) 中的 `AFDTransferContext.metadata` 描述层、stage 和 token 布局，`states` 保存单次传输的后端状态。若走 routed-experts 路径，还要在权重加载后核对 `moe_layer_indices` 和 `experts_spec`，实现 `max_received_rows`、`run_experts()`、`synchronize_lanes()`，供 [专用 F Runner](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/v1/worker/ffn_routed_experts_model_runner.py) 预留工作空间和同步流。

**第三步，接入驱动方式。** 同步实现提供 `AFDControlPlane`，实现 `send_dp_metadata_list`、`recv_dp_metadata_list`、`update_state_from_dp_metadata`，区分网络消息和本地状态更新。退出时应能解除阻塞接收。当前 [GPU F Runner](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/v1/worker/ffn_model_runner.py#L88-L91) 要求控制面存在。新增无控制面的 GPU 后端还要扩展 Runner、Worker 选择和异步配置。异步路径按需实现 `attention_step()`、`ffn_session()`，处理失败通知、停止接收和排空在途请求。

**第四步，注册工厂和模型侧 Runner。** 在 [factory.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/connectors/factory.py#L118) 加入映射。下面仅示范与 CUDA P2P 数据契约完全兼容的情况，注册名称和模块均为示例。

```python
AFDConnectorFactory.register_connector(
    "AcmeAFDConnector",
    "afd_plugin.connectors.gpu.acme",
    "AcmeAFDConnector",
    attention_moe_runner=(
        "afd_plugin.model_executor.ffn.remote",
        "AFDRemoteMoERunner",
    ),
    attention_moe_device="cuda",
)
```

[build_expert()](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/ffn/remote.py#L410) 按设备和注册信息构造 A 端 MoE Runner。若需要 A 端 top-k，检查 `AFDRoutedExpertsMoERunner` 的协议是否适用。NPU 对照 [npu/remote.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/ffn/npu/remote.py)，注册时指定 `attention_moe_device="npu"`。可选后端库应延迟导入。

**第五步，打通所有配置和选择逻辑。**

- [config.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/config.py#L29) 更新 `SUPPORTED_AFD_CONNECTORS` 和 `validate_afd_config`。若是异步，检查 `is_afd_async_dp` 等只识别现有 CAM 名称的判断。
- [validation.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/validation.py) 检查 `GPU_MRV2_CONNECTORS`、`validate_gpu_model_runner_v2_config` 或 `validate_npu_model_runner_v2_config`。Ascend 还需检查 [feature_validation.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/compat/npu/feature_validation.py)。在创建通信资源前拒绝不支持的组合。
- [GPU F Worker](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/v1/worker/ffn_worker.py#L35) 按 connector 子类选择 Runner，但 [模型侧判断](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/model_utils.py#L54) 还会按 `DEEPEP_M2N_CONNECTORS` 判定是否由 A 做 top-k。逐处核对新协议的能力和各模型限制，避免仅靠改名单来继承无关的限制。若要支持独立服务，另查 [GPU backend](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/ffn_faas/platforms/gpu/backend.py#L94) 等入口的具体类型检查。
- 用 [配置示例](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/docs/configuration.md) 启动两端。常规 Worker 模式的 `role` 分别是 `attention`、`ffn`，两端的 connector、会合地址、端口、拓扑和路由策略要匹配。私有参数进入 `connector_extra_config`。

**第六步，验证协议。** 参照 [connector 单测](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/tests/unit/connectors) 验证非法配置、rank 映射、元数据编解码和关闭。设备上先用可预测的张量测试往返、不同 rank 的不等长输入、空路由、两次连续请求和中途退出，再接一个已知正确的模型。若计划支持图回放或 DBO，再增加对应的缓冲区及并发测试。

## 3. 支持一个新模型

以下用假设的 `AcmeMoeForCausalLM` 说明。建议先用原生 vLLM 在目标硬件和精度下建立基线，再选一条现有 connector 路径。没有给定目标硬件时，可先用下面的模板选择实现方向。

| 模型特征 | 优先阅读 | 可借鉴的部分 |
|---|---|---|
| 标准 MoE，既要完整 FFN 又要专家拆分 | [qwen3_moe.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/qwen3_moe.py) | 注入 decoder layer、按角色构造、权重过滤、专家模型 |
| dense 与 MoE 交替，含共享专家 | [deepseek_v2.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/deepseek_v2.py) | MoE 层表、共享专家、router logits、缩放 |
| 原生层自行产生 router logits，目标为 M2N | [gemma4.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/gemma4.py) | 复用原生模型，只替换远端专家工厂 |
| 混合注意力、带门控共享专家或外层多模态封装 | [qwen3_5.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/qwen3_5.py) | 文本子模型入口、共享专家与权重归属 |
| Ascend 专用执行 | [NPU 模型](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/npu) | 配套检查 NPU 算子、模型限制、权重格式和执行循环 |

### 3.1 先画出原生单层的计算顺序

从 checkpoint 的 `hf_config.architectures` 和 vLLM 原生模型实现出发，记录 dense / MoE 层号、norm 和 residual 位置、路由计算精度、top-k 归一化、共享专家、路由缩放、量化 scale 和原生权重名。对每一类层明确哪些输入跨端传输、谁合并结果。

以 4 层示意模型为例，假设第 0、2 层是 dense，第 1、3 层是 MoE。

- 若按 GPU P2P 完整 FFN 方式执行且 gate 在 F，则 A 每个 stage 依次发送 0、1、2、3 层，F 需要构建相应的 dense 和 MoE。`get_experts_layer_indices()` 仍然只返回 `(1, 3)`。
- 若按 DeepEP M2N 执行，A 本地完成 0、2 层，只在 1、3 层分发专家任务。共享专家的位置以及合并前后缩放要按原模型实现。A 和 F 都必须认同 `(1, 3)` 的层号和顺序。

如果一端等 4 层、另一端只发 2 层，第一次前向就可能阻塞。可在调试中对照两端实际的 `(layer_idx, stage_idx, token_count)` 序列，路由后的行数按分发方案核对，不要求每个 rank 的行数相等。

### 3.2 建立模型适配器

在 `afd_plugin/model_executor/models/acme_moe.py` 新建适配器，优先复用原生 vLLM 的构造钩子和 forward。根据 [model_utils.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/model_utils.py#L143) 和 [remote.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/ffn/remote.py) 选择所需接口。

| 路径 | A 端 | F 端 |
|---|---|---|
| 完整 FFN | 远端 dense 用 `RemoteFFNProxy`，MoE 可通过 `use_remote_experts_factory` 和 `build_expert` 构建远端 Runner | 按层构建原生 MLP / MoE，由 `compute_ffn_output` 运行 |
| A 传 router logits | 本地 gate，发送隐藏状态与 logits | 实现 `get_experts_routing_spec` 和 `compute_experts_output`，遵循 `AFDRouterLogitsModelHooks` |
| A 传已选路由 | A 算 top-k，处理本地分支，保证 TP 下每个有效 token 只发送一次 | 提供 `get_routed_experts(layer_idx)` 和 MoE 层号；按需用独立的专家模型 |

外层可继承 `AFDCausalLMHooks`，内层用 `AFDModelHooks`，按路径选择对应子类。若原生文本模型位于更深的包装层，重写 `afd_inner_model()`。若模型额外需要 input IDs 或已有 top-k 张量，核对 `afd_requires_input_ids`、`afd_requires_attention_routing` 与所选后端的实际载荷。

### 3.3 加载正确的权重

- A 保留本地 attention、norm、输出头以及属于 A 的 gate、dense 或共享专家。F 加载实际执行的 FFN / 专家权重，处理量化 scale、打包权重和层号前缀。优先沿用原生 loader，参考 [角色过滤工具](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/_weight_utils.py)。
- 对 M2N，可继承 [AFDFFNExpertsModel](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/ffn/experts_shell.py)，提供 `FFNExpertsSpec` 的 `ffn_submodule`、`is_moe_layer`、`build_sparse_block`、`is_routed_expert_weight`，按需定制专家访问器、权重映射与校验。保留全局层编号。
- 权重分配和计算归属可有差别。例如 [Qwen3 MoE](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/qwen3_moe.py#L69-L91) 在 A 路由时仍可在 F 保留 gate 参数满足原生严格加载。验证时既要查缺失或意外加载的参数，也要查 gate、共享分支和缩放是否仅计算一次。

### 3.4 注册别名并限制支持范围

在 [afd_plugin/__init__.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/__init__.py#L132-L179) 把以下映射合入 `_MODEL_REGISTRATIONS` 的构造过程。键写原生架构名，`register_afd()` 自行加 `AFD` 前缀。第二项只用于单独的 F 端专家模型。

```python
_ACME_MODEL_REGISTRATIONS = {
    "AcmeMoeForCausalLM": (
        "afd_plugin.model_executor.models.acme_moe:AFDAcmeMoeForCausalLM"
    ),
    "AcmeMoeRoutedExperts": (
        "afd_plugin.model_executor.models.acme_moe:AFDAcmeMoeRoutedExperts"
    ),
}
# 在 _MODEL_REGISTRATIONS 的字典里展开 **_ACME_MODEL_REGISTRATIONS
```

如果选择独立的专家模型，在 [model_utils.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/model_executor/models/model_utils.py#L31-L35) 的 `_ROUTED_EXPERTS_MODEL_ARCHITECTURES` 中增加 `"AcmeMoeForCausalLM": "AFDAcmeMoeRoutedExperts"`。若两端共用按角色构建的模型，可省略此映射和第二个注册项。

支持 DeepEP M2N 时，在 [validation.py](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/afd_plugin/validation.py#L52-L72) 的 `ATTENTION_ROUTING_MODEL_ARCHITECTURES` 中加入主架构及实际使用的专家架构（均不带 `AFD` 前缀）。若 A 的 TP rank 不能正确切分 token，首版用 `ATTENTION_TP1_MODEL_ARCHITECTURES` 限制 TP=1。模型自身还要拒绝未实现的量化、共享专家、LoRA、投机解码、多模态等组合，并给出具体原因。

### 3.5 验证与提交

| 阶段 | 可观察的通过条件 |
|---|---|
| CPU 单测 | 原生模型查找不变，AFD 别名能选到正确的类；非法配置及早失败；层号和权重过滤与预期一致 |
| 单层对照 | 固定输入和权重，比较原生与 AFD 的 gate 分数、选中专家、权重、共享分支及残差合并前后的输出；为各 dtype 记录容差 |
| 最小端到端 | 选平台已支持的最小拓扑，先跑 eager、单请求、prefill 与多步 decode。用同一 checkpoint、tokenizer、精度和解码参数比较 token、logprobs，记录首个偏差 |
| 扩展与退出 | 再测并发、不等长 batch、不同并行度、图回放、双微批重叠（DBO）和量化。单独验证空闲退出、在途退出、重启和失败传播 |

在仓库根目录执行仓库推荐的基础检查。硬件验证需要另行准备目标环境。

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

可复用 [模型单测](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/tests/unit/model_executor/models)、[Qwen3 E2E](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/tests/e2e/models/qwen3_moe/test_qwen3_moe.py)、[设备测试](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/tests/gpu) 和 [E2E 说明](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/tests/e2e/README.md)。提交时同步更新 [支持矩阵](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/docs/support.md) 与 [部署示例](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057/recipe)，分开记录已注册、已通过配置校验、已验证精度和已验证退出的组合。
