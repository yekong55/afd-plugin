# DeepEP、StepMesh 与 GLM-5.3 开发记录

六张 H20 已跑通 GLM-5.3 第 3 层真实权重回放，保留 256 个路由专家和 Top-8。下一步验证 vLLM 双端服务、四层前向与原生专家内核。

本记录对应 afd-plugin 基线 `7825a29`、StepMesh 基线 `1a66843` 加各自工作区改动。两者是独立仓库。基线提交只标识开发起点，复现时需带上两边的本地修改和新增文件。配置及依赖见 [StepMesh 使用指南](STEPMESH_CONNECTOR_USER_GUIDE.md) 和 [安装说明](../installation.md)。

## 开发过程与验证边界

| 阶段 | 已实现 | 现有证据 | 接下来验证 |
| --- | --- | --- | --- |
| 定向通信 | StepMesh CUDA 扩展增加 `server_rank`，每个 A 独立连接一组 F | 早期六张 H20 跑通过定向 CUDA/RDMA 收发 | 部署时核对实际加载的扩展路径 |
| DeepEP 1.2.1 | A 端独立 EP 组，dispatch、分组、回传、combine | 早期 2A4F、每 F 一个合成专家、Top-2，A0/A1 最大绝对误差均为 0 | 新版先回归单专家帧 |
| Eager 与微批 | 各阶段独立 Buffer、请求、流和事件，F 收到后立即回传 | 早期 H20 上 Eager、DBO2、XBO3/4 共 6,300 行输入，七个检查点通过 | 多专家实机微批与性能 |
| GLM-5.3 | 前四层提取、BF16 转换、角色注册、权重过滤、单层参考计算 | Transformers 5.14.1 在 CPU 上加载四层，缺失、多余、形状不符均为 0 | vLLM 实际加载、专家内核与端到端结果 |
| 每 F 多专家 | 分组帧、连续专家范围、按 F 分配容量，兼容单专家 | 本地 CPU 模拟通信，覆盖全部专家、空闲 F、热点及多阶段逆序收回 | 多专家微批和双端服务 |

早期 H20 记录使用 PyTorch 2.11.0+cu130、DeepEP 1.2.1+73b6ea4 和 vLLM 0.26.0 的元数据及微批接口。正式 Worker 代码按 vLLM 0.34.0 开发。每次记录都要写清启动入口和实际版本。详见 [H20 历史数据](STEPMESH_CONNECTOR_USER_GUIDE.md#observed-single-node-results)。

## 谁负责路由，谁持有权重

A、F 分别表示 Attention 和 FFN Worker。TP1 下每个 Worker 用一张 GPU。F 端利用静态 EP 划分权重，逐层收到本地专家的输入后直接计算和回传。专家路由的 All-to-All 在 A 组内进行。

| A | 代理的全局专家 | F | 组内 server_rank | F 持有的全局专家 |
| --- | --- | --- | --- | --- |
| A0 | 0–127 | F0 | 0 | 0–63 |
| A0 | 0–127 | F1 | 1 | 64–127 |
| A1 | 128–255 | F2 | 0 | 128–191 |
| A1 | 128–255 | F3 | 1 | 192–255 |

对任意专家总数 E、A 数和 F 数，要求 F 能被 A 整除，E 能被 F 整除。每个 A 代理 E/A 个专家，连接 F/A 个物理服务器。每个 F 持有 E/F 个连续专家。16A256F 时每个 A 代理 16 个专家，每个 F 持有 1 个。

例如一个 Token 同时命中 63、64、65、127、128、191、192、255。DeepEP 将该 Token 送到两个 A 各一次，A0 分给 F0 一行、F1 三行，A1 分给 F2 和 F3 各两行。F1 的本地编号为 0、1、63。返回后，各 A 按保留的行号和权重做 FP32 累加，转为 BF16 后用原 dispatch handle 做 combine，恢复源 Token 顺序。

```mermaid
sequenceDiagram
    participant S as 源 A
    participant P as 代理 A
    participant F as 目标 F
    S->>S: Dense 0–2，层 3 Attention 和 Router
    S->>P: DeepEP dispatch，按目标 A 去重
    P->>P: 展开本地专家路由，保留行号和权重
    P->>F: StepMesh 请求，专家行数和 BF16 输入
    F->>F: 按本地专家分组执行 SwiGLU
    F-->>P: 相同分组顺序的 BF16 输出
    P->>P: 按原始路由加权，恢复 dispatch 布局
    P-->>S: DeepEP combine
    S->>S: 加共享专家输出，继续模型前向
```

源 A 与代理 A 可以是同一个进程。GLM 使用 sigmoid 分数加修正偏置选专家，取原分数归一化，路由贡献只乘一次 2.5。F 每行使用单位权重，共享专家在 A 上计算。

## 修改代码时从哪里开始

| 问题 | 代码入口 | 需要保持的行为 |
| --- | --- | --- |
| A/F 模型选择 | [模型映射](../../afd_plugin/model_executor/models/model_utils.py)、[GLM 实现](../../afd_plugin/model_executor/models/deepseek_v2.py)、[配置校验](../../afd_plugin/validation.py) | A 保留 Dense、Router、共享专家。F 按全局区间选权重，原生模块还会加载 gate 参数 |
| 正式 F 服务 | [AFDFFNWorker](../../afd_plugin/v1/worker/ffn_worker.py)、[RoutedExperts Runner](../../afd_plugin/v1/worker/ffn_routed_experts_model_runner.py) | vLLM Worker 选择 FFN 专家模型，逐层校验实际 expert_ids 和分配范围 |
| 进程和地址 | [布局](../../afd_plugin/connectors/gpu/stepmesh/layout.py)、[控制面](../../afd_plugin/connectors/gpu/stepmesh/control.py) | 每个 A 一个 scheduler。所有进程在启动时核对拓扑、专家数、层、宽度、TopK、容量与 Lane 数 |
| 路由与聚合 | [DeepEP](../../afd_plugin/connectors/gpu/stepmesh/deepep_comm.py)、[连接器](../../afd_plugin/connectors/gpu/stepmesh/connector.py) | 每个有效 TopK 路由展开一行，返回后每条只加权一次 |
| 定向收发 | [传输](../../afd_plugin/connectors/gpu/stepmesh/transport.py)、[帧格式](../../afd_plugin/connectors/gpu/stepmesh/protocol.py) | 一个 F 每层每阶段一次 push_pull，回包的分组与请求一致 |
| 多阶段 | [流和事件](../../afd_plugin/connectors/gpu/stepmesh/execution.py)、[F 端调度](../../afd_plugin/v1/worker/routed_schedule.py) | 等本阶段回包和读取结束再复用；微批回退时保留单阶段容量 |
| 独立验证 | [六卡启动器](../../tests/gpu/stepmesh_ep2.py)、[GLM 回放](../../tests/gpu/stepmesh_glm53.py) | Python 多进程直接创建连接器，F 使用参考投影。正式服务还需验证 vLLM 专家内核 |

同级 StepMesh 仓库的 `docs/directed_cuda.md` 记录定向 API，`fserver/csrc/public.hpp` 和 `include/ps/internal/af_route.h` 是排查入口。部署时两端一起更新，确保 Python 加载带定向接口的 `fserver_lib`。

### 帧、容量和排错

单专家 v1 帧头为 64 字节。多专家 v2 增加每个本地专家的 int64 行数，补齐到 64 字节。64 个专家共用 576 字节帧头。按本地编号递增排列有效行，空专家的计数为 0。整张 F 空闲也要收发帧头，保证层与阶段同步。F 端将行数转成累积结束位置 `expert_ends`，相邻位置可以相同。

每 F 行数上界为 `A × 每 A Token 上限 × min(TopK, E/F)`。预热按最大帧长注册，运行时只传有效载荷。2A4F、宽度 6144、每 A 128 Token 时上界 2,048 行，单 Lane 每 A 约 96 MiB、每 F 约 48 MiB。每 F 另需约 4.5 GiB 路由权重。DeepEP、KV Cache 和算子工作区另计。

| 首个失败位置 | 优先核对 |
| --- | --- |
| 启动握手或预热 | 六个进程的版本、端口、物理 F 数、专家区间、最大帧、RDMA 注册 |
| CP1 输入、CP2 dispatch | 源 Token 标识、目标 A 去重、本地专家编号和无效路由 |
| CP3 拆分、CP4 接收 | 全局专家与组内服务器映射、每组行数、空分组、层和 Lane |
| CP5 专家、CP6 回包 | 权重编号、投影顺序、单位权重、返回行序和复用时机 |
| CP7 combine | 原始 handle、权重、BF16 舍入位置及源行恢复 |
| 单层过而服务失败 | 原生模型别名、微批顺序、共享专家与路由缩放、实际内核和依赖版本 |

## 无 GPU 时的开发与回归

从 afd-plugin 根目录执行。下列命令使用本地 Python 环境，预览地址只用于打印拓扑。

```bash
python -m pytest -q tests/unit/config/test_validation.py \
  tests/unit/package/test_package.py \
  tests/unit/model_executor/models/test_model_utils.py \
  tests/unit/model_executor/models/test_deepseek_v2_construction.py \
  tests/unit/package/test_docs_contracts.py \
  tests/unit/connectors/gpu/stepmesh \
  tests/unit/model_executor/models/test_glm53_weights.py \
  tests/unit/model_executor/models/test_glm53_moe.py \
  tests/unit/v1/worker/test_ffn_routed_experts_model_runner.py \
  tests/unit/model_executor/ffn/test_remote.py
python tools/pre_commit/check_docs.py
python -m afd_plugin.connectors.gpu.stepmesh.capacity \
  --attention 2 --ffn-ranks 4 --experts 256 --top-k 8 \
  --width 6144 --tokens-per-rank 128 --lanes 1
python -m tests.gpu.stepmesh_ep2 --host 192.0.2.10 --gpus 0,1,2,3,4,5 \
  --glm53-dir ./GLM-5.3-AFD-4L --dry-run
```

最近一次上述测试范围在 Windows CPU 环境为 314 通过、4 跳过。3 个模块缺少 vLLM，另 1 项需要已安装的插件。模拟通信覆盖均衡分布下全部 256 个专家、热点 F3 收到全部 256 行、其他 F 空闲、两阶段及三阶段逆序回收。小型权重用于 CPU 连接器测试。

可继续离线推进的工作按依赖排序如下。

1. 准备 vLLM 0.34.0 双端服务启动和结果采集脚本。验收时检查每个 F 的加载区间、层号和进程实际可见的设备。
2. 扩展真实回放到多阶段，覆盖不等长切分、单阶段回退与恢复。现有 GLM 回放只接受单阶段。
3. 给等待回包、F 端阻塞接收与退出增加故障注入，检查超时后能定位角色、层和阶段。
4. 评估 F 端固定地址的分桶计算和 CUDA Graph。当前路径仍有动态分组、主机读取和阻塞等待，完整图回放待开发。

## 第一次六卡窗口

### 先确认输入和版本

此前在 211 上建立的四层目录为 `/data3/duqiqi/models/models/GLM-5.3-AFD-4L`。其中 `source/` 仅包含原始索引、必要配置和 1、20、38、39、40、141 号分片。`fp8/` 和 `bf16/` 是独立四层模型，分别校验了 1,642 与 836 个张量。层 3 复用前面 DSA 的索引，保留三层 Dense 和第一层 MoE，关闭 MTP。提取过程见 [权重工具](../../afd_plugin/model_executor/models/glm53_weights.py)。

`prefix-moe.safetensors` 保存真实前向的 x、y、ids、weights。历史 CPU 样例有 7 个 Token、56 条路由、40 个活跃专家。专家 ID 配对后全匹配，权重最大绝对差约 1.19e-7，最大逐 Token 相对 L2 约 0.468%。四层模型提前使用了最终 Norm 和 LM Head，验收重点是中间层和有限值。可用以下命令复核参考数据。

```bash
export DEST=/data3/duqiqi/models/models/GLM-5.3-AFD-4L
CUDA_VISIBLE_DEVICES="" python -m afd_plugin.model_executor.models.glm53_moe \
  "$DEST/bf16" --input "$DEST/prefix-moe.safetensors"
```

### 六卡联调顺序

先在宿主机执行 `nvidia-smi`，等至少六张卡空闲。选择两张 NVLink 互通的 A 卡。确认容器内代码包含多专家版本，检查挂载路径、网卡、GPUDirect RDMA 和连续四个端口。按 [单机环境准备](STEPMESH_CONNECTOR_USER_GUIDE.md#single-node-2a4f-check) 配置扩展路径、`RDMA_IP` 和按 A0、A1、F0、F1、F2、F3 排序的 `IDLE_GPUS`。每轮启动前复查占用。

1. 先运行单专家基线。两端最大绝对误差应为 0，检查七个边界。

   ```bash
   python -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" \
     --stages 1 --check-tokens --repeats 5
   ```

2. 使用相同六卡运行真实 GLM 单层回放。两个 scheduler 由启动器创建。原始输入按奇偶行分给两个 A，每个 A 最多 16 行。A0/A1 应分别报告 4/3 个 Token、32/24 条路由。按专家 ID 对齐后核对权重，容差为 atol 1e-6、rtol 1e-5，逐 Token 相对 L2 上限为 2%。

   ```bash
   python -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" \
     --glm53-dir "$DEST" --repeats 2
   ```

3. 回归合成负载的原生微批。依次设 `STAGES` 为 2、3、4。记录各阶段结果、回退与恢复。性能采集另按 [固定工作量基准](STEPMESH_CONNECTOR_USER_GUIDE.md#fixed-work-benchmark) 执行。

   ```bash
   python -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" \
     --native-ubatching --stages "$STAGES" --check-tokens --repeats 5
   ```

4. 在目标 vLLM 环境验证正式服务。按使用指南单独启动两个 scheduler，A/F 分别用 DP2/DP4、TP1、静态 EP、BF16、Eager，启用 A 端 gate。先比较同一 BF16 四层模型的单请求，逐层核对输入、路由、共享输出、合并结果和 logits，再做并发、长短批与退出测试。此项待实机验收。

### 每次测试后追加记录

| 日期与执行人 | 两仓库版本及未提交差异标识 | 容器、驱动和依赖 | GPU、网卡、拓扑 | 入口、命令、输入哈希 | 结果、首个失败点与日志 | 下一项 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-25，Codex | 两仓库基线加工作区改动，临时共享启动器 | vLLM 0.26.0、Torch 2.11.0+cu130、DeepEP 1.2.1+73b6ea4、驱动 580.95.05 | 211，H20 0–5，eth6，2A4F | stepmesh_ep2，见下 | base2.log、glm.log 均通过 | 正式 Worker 验证 |

保留启动日志、两个 A 的误差、四个 F 的专家范围与有效行数。记录跳过项和失败前最后一条成功消息，后续从第一处偏差复现。

### 2026-12-25 共享六卡短测

日志目录为 `/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/glm-short-QAHXTf/`，容器为 `duqiqi_vllm_0.26`。经授权与 SGLang TP8 共享，临时启动器核对原进程 PID，要求每卡至少 16 GiB 空闲、利用率不高于 5%，计算进程 PyTorch 分配上限设为 8 GiB。仓库启动器默认要求空闲 GPU。结束后原有八个进程仍在。

- `--port 29380 --check-tokens --stages 1` 单专家合成基线通过。CP1/CP7 各 116 行，CP2 共 148 行，CP3–CP6 各 232 行，A0/A1 最大绝对误差均为 0。
- `--port 29384 --glm53-dir "$DEST" --repeats 2` 两轮通过。每轮 A0 为 4 个 Token、32 条路由，A1 为 3 个 Token、24 条路由。最大逐 Token 相对 L2 分别为 0.00479349 和 0.00450246。每 F 加载 64 个 BF16 专家，样例实际命中 40 个专家。
- 真实回放用原生 CPU 捕获数据校验 Top-8 ID、配对权重与含共享专家的输出。F 使用参考投影，七点打标用于合成基线。共享负载下只记录正确性。
- `prefix-moe.safetensors` 的 SHA-256 为 `865848887f480d4ce43ddc24f36b433b53cda2f5d8e3b41fed962120719732d0`。
