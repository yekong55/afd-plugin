# DeepEP、StepMesh 与 GLM-5.3 开发记录

GLM-5.3 四层 BF16 模型已在六张 H20 上完成独立 FFN Service 的 Eager 逐层对照、协调停机和同端口重启。

## 迁移前功能基线

下一阶段见 [DeepEP Low Latency 迁移方案](STEPMESH_LL_MIGRATION.md)，其中的 LL 功能仍待实现。

插件代码基线为 `3f11889`，StepMesh 通信库基线为 `1ab9b7c`。
以下记录两条路径各自的验证结果。插件仍调用普通 push_pull 和 wait，
StepMesh 的 GraphProxy 已独立验证，尚未用于四层模型的服务回归。

| 仓库与提交 | 已实现功能 | 验证入口 |
| --- | --- | --- |
| afd-plugin `c7b6999` | StepMeshAFDConnector、DeepEP 1.2.1 Normal、独立 FFN Service、GLM-5.3 真实专家加载、单 F 单专家及多专家、服务退出和重启 | [启动指南](STEPMESH_CONNECTOR_USER_GUIDE.md) |
| afd-plugin `764505d` → `1b25f0a` | DBO2、XBO3/4、A/F 加权、FP32 权重批量打包、EP2 高精度对照、分段图、连续批处理与 DP 不均衡验证 | [Token 调试](STEPMESH_TOKEN_DEBUG.md)、[三路对照](../../tests/gpu/stepmesh_three_way.py) |
| afd-plugin `3f11889` | A 端复用 vLLM 0.34 分段捕获与重放，A/F 图开关独立，F 端保留原专家图 | [连续批处理](../../tests/gpu/stepmesh_live.py)、[固定输入比对](../../tests/gpu/stepmesh_graph_compare.py) |
| StepMesh `1c5a801` | 定向 CUDA RDMA、回传、接收区注册及服务退出 | StepMesh 仓库的 `docs/directed_cuda.md` |
| StepMesh `d2b5b8b` → `1ab9b7c` | GPU Doorbell、单个 CPU Proxy 轮询多个 F 和 Stage、按有效行数批量发送、按 Stage 等待与复用 | StepMesh 仓库的 `docs/graph_proxy_cuda.md` 和 `docs/graph_proxy_stages.md` |

### 回归范围

- 插件端到端使用 GLM-5.3 BF16 前四层（3 Dense + 1 MoE），2A4F，每个 A 代理
  128 个逻辑专家，每个 F 持有 64 个专家，覆盖 256 专家及 Top8。
  10 组连续批处理校验通过。仅 A 开图的 XBO4 与同布局关图基线在固定输入下
  480 个位置的完整 logits 相等。其余组合的验证范围和停服日志见下节。
- 通信库独立验证覆盖 1A2F 和 1A4F 各 2、3、4 Stage，六组共 96 次图重放，
  另有三组单通道与 Eager 回归。测试由 F 执行加法，主动延迟回包来检查
  Stage 能否独立推进。该测试未运行 vLLM 调度和真实专家。

### 迁移时仍需完成

1. 保留现有 Normal 路径作为对照，验证 DeepEP Low Latency 的专家布局、
   TopK 加权和跨 Stage 的缓冲区与 Handle 生命周期。
2. 在插件中对接 GraphProxy，分别处理单 F 单专家与单 F 多专家布局。
   验证零行、容量回退、DP 不均衡和服务退出时双方的收发顺序。
3. 在真实模型上验证图内通信、逐层数值和完整 logits。独立核对 vLLM 0.32
   的插件接入点。现有结果不覆盖完整模型、跨机部署或生产规模的性能。

## A 端复用 vLLM 分段图和两端独立开关

基线为 `feature/stepmesh-dbo-xbo` 的 `1b25f0a`。新分支
`feature/stepmesh-attention-graph` 基于该提交，保留原有独立 FFN 服务和 ExpertGraph。

### 启动

在所有进程使用相同的环境配置。以下示例使用 GLM-5.3 四层配方，A 捕获解码计算，
F 以 Eager 运行。

```bash
export AFD_ATTENTION_CUDA_GRAPH=1
export AFD_FFN_CUDA_GRAPH=0
export AFD_GRAPH_MAX_ROWS=128
export AFD_STAGES=4
export AFD_AGGREGATION=ffn
# 先设置 MODEL_PATH、RDMA_IP、A_GPUS、F_GPUS，按原顺序启动两个调度器和 A/F。
bash recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh attention --dry-run
bash recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh ffn --dry-run
```

| A 开关 | F 开关 | graph_roles | 实际行为 |
| --- | --- | --- | --- |
| 0 | 0 | 不传 | 两端 Eager |
| 1 | 0 | attention | A 按 V2 描述符重放，F 每次直接执行专家 |
| 0 | 1 | ffn | A Eager，F 按收到的有效行数决定能否重放 |
| 1 | 1 | both | 保持原有策略，A 重放且 F 行数符合容量时 F 重放 |

开关仅接受 0、1。未指定的开关继承旧配方的 AFD_GRAPH_MAX_ROWS 逻辑，
未指定行数或行数为 0 时默认关闭，正数时默认开启。显式开图且未指定行数时取 128。
任一端开启时需传正数作为共享配置，A 的捕获尺寸仍由 vLLM 决定。非配方部署在
两端的 connector_extra_config 传相同的 graph_roles 和 graph_max_rows。
开图端用 FULL_DECODE_ONLY，关闭端用 --enforce-eager。两端会校验角色与本地执行方式，
并在建立通信前比对参数。切换组合需同时重新启动。仅开 F 时控制消息没有单独的
Decode 标志，因此包括符合行数限制的 Prefill 在内，非预热非捕获步骤均可使用专家图。
空请求不执行专家计算，超容量时走 Eager。

### 复用范围

V2 管理描述符、捕获流、内存池、DP 协调和回退。官方 afd-plugin 继续负责模型运行及
控制元数据。StepMesh 使用 vLLM 0.34 的 BreakableCUDAGraphCapture.add_eager、
_end_segment、num_eager_breaks 和 replay，删除本地分段列表和重放循环。
保留以下兼容点。

- FULL 路径直接创建 torch.cuda.CUDAGraph。仍仅在 capture_model 期间临时替换
  cudagraph_utils 模块内的工厂视图，finally 恢复，不修改全局 torch.cuda。
- 微批工作线程可以跨线程结束同一流上的捕获。按流查找当前图，用 relaxed 模式
  开始片段，保留 PyTorch 检查参数，不激活 PIECEWISE 的线程局部装饰器。
- 官方 add_eager 在捕获时调用一次函数。此时只登记边界，重放时才执行真实收发。
  DeepEP 1.2.1 的动态路由和 StepMesh 通信仍在图外。

升级 vLLM 时需核对 FULL 工厂、BreakableCUDAGraphCapture 私有接口与线程行为。
没有修改 F 端图内核、输入填充或缓存键。

### 211 六卡回归

环境为 vLLM 0.34 V2、DeepEP 1.2.1、GLM-5.3 BF16 四层、2A4F、256 专家、
Top8、F 端加权。工作目录为 211 上的
`/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/refactor-UqzMj6`。
每轮启动前检查 nvidia-smi。连续批处理使用 tests/gpu/stepmesh_live.py，
覆盖请求加入与退出、混合 Prefill/Decode、DP 不均衡、取消和恢复。
下表记录 A 实际以目标微批数重放的步数和四个 F 进程合计的专家图调用次数。
两个计数的单位不同，不能用来估算加速比。F 调用次数由部署副本加日志统计。

| A/F 开关 | 单批 | DBO2 | XBO3 | XBO4 |
| --- | --- | --- | --- | --- |
| 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| 1/1 | 78/372 | 29/432 | 25/540 | 23/616 |
| 1/0 | 未测 | 未测 | 未测 | 25/0 |
| 0/1 | 未测 | 未测 | 0/399 | 未测 |

10 组请求校验通过，两个调度器、客户端、A 和 F 的退出码均为 0。
关图单批与关图 DBO2 在 MPClient 清理完成后，API 输出协程打印了 EngineDeadError。
两个 DP 的 Executor 随后均报告 Worker 正常退出。该日志仅在停服时观察到，
与 vLLM 0.34 在取消输出队列任务时投递 EngineDeadError 的行为一致，未屏蔽日志。

另用仅 A 开图的 XBO4 对比旧版同布局关图基线，固定 Token 和解码前缀，
每个 DP 批量依次为 12、4、8、16、1、7、12。批量 16 回退，末次 12 复用首次图。
56 个张量共 480 个位置，每个位置 154880 个 logits 均逐元素相等。
此结论只覆盖该组固定输入。复核命令在上述目录的 0.34 容器环境中执行。

```bash
python3 -m tests.gpu.stepmesh_graph_compare ../dyn-z1Npv1/e4 afix4 --dynamic
```

## 211 连续批处理和 DP 负载不均衡

211 路径 `/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/live-08nPYd`。
使用 vLLM 0.34、GLM-5.3 BF16 四层、2A4F、F 端加权和原生显存缓冲区。
没有替换 Scheduler 或限制请求入队。测试插件只观察 execute_model 与真实图重放。
单侧空闲时保留 dummy forward，排除零 Token 的调度清理和 V2 的 _warmup_N_ 请求。
每轮 nvidia-smi 检查记录在 matrix.log 和 extra.log。

在隔离目录中为每次服务运行创建一个全新的空目录，设置 A 端 AFD_LIVE_TRACE
为该目录的绝对路径，使用 glmfixed 插件入口，勿开启 GLM_FIXED_TRACE。
211 的独立副本使用 glmlive 直接指向同一观察器。AFD_STAGES 取 1/2/3/4，
AFD_GRAPH_MAX_ROWS 分别取 0 或 128。两个进程组使用同一组配置。服务启动后运行

```bash
python -m tests.gpu.stepmesh_live "$AFD_LIVE_TRACE" --graph
# 服务正常停止后，若测试目录有 ffn.log 还会检查四个 F 的停止状态和计数。
python -m tests.gpu.stepmesh_live_check "$AFD_LIVE_TRACE" --stages "$AFD_STAGES" --graph
```

非图模式两条命令均去掉 --graph。客户端固定本机 29401 端口，校验请求数、
提示长度、输出长度、结束原因和断流后的重复请求。检查器要求观察到在途新增、
提前结束、混合 prefill/decode、双向空闲、双侧非空且负载不同、DP 状态一致。
图模式还要求实际命中目标微批图并回退，每个 MoE 层每微批两个收发边界。
FFN 的 completed_batches 包含预热和双侧 dummy 步，不能与业务步数直接比较。

| 目录 | 业务步 | 目标阶段步 | 图重放步 | 目标阶段图重放 | 双侧非空且不等的目标阶段图重放 |
| --- | ---: | ---: | ---: | ---: | ---: |
| e1 | 67 | 67 | 0 | 0 | 0 |
| e2 | 67 | 18 | 0 | 0 | 0 |
| e3 | 67 | 9 | 0 | 0 | 0 |
| e4 | 67 | 7 | 0 | 0 | 0 |
| g1 | 67 | 67 | 52 | 52 | 17 |
| g2 | 67 | 25 | 41 | 8 | 8 |
| gp3 | 97 | 41 | 68 | 24 | 11 |
| gp4 | 97 | 38 | 71 | 24 | 12 |

e1 至 e4 是关图运行。g1、g2 是首轮，g3、g4 首轮在 8 对 6 时使用多微批
Eager，单阶段才命中图，不能算完成多微批图验证。gp3 和 gp4 增加 12 对 11 和
12 对 12 请求，分别命中 11+13 和 12+12 步多微批图。仓库客户端对全部图配置
保留这两组追加流量。全部验收轮次中断开的请求仅调度 3 步，四个 F 的步数与
阶段分布一致，五个进程组均以 0 退出。详见 verified.txt 和各轮 *.summary.json。

相对 e1 的 29 条共同完成请求（排除主动断流和追加波次），e2/e3/e4 分别有
5/2/2 条生成序列不同，g1/g2/gp3/gp4 分别为 0/3/2/2。请求异步进入，微批布局
和后续解码前缀不固定，未对这些分叉做逐层归因。此处验收调度、传输与恢复，
不承诺不同调度之间自由生成逐 Token 相同。生产调度和通信算法未修改。

## 211 四层模型整批、微批与 AFD 对照

原始目录 `/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/align-GPe43B`。
在该目录执行 `python3 -m tests.gpu.stepmesh_three_way . > report.jsonl`，
或查看已保存的 `all.jsonl`。每条记录包含模式、解码步、DP、微批、各检查点的
[最大逐行相对 L2、最大绝对误差、不同元素数] 和选词变化。0 为预填充。
所有组使用同一份 BF16 四层权重、Eager、禁用前缀缓存，12 条提示在两个 DP 重复，
强制三个解码前缀，先保存原始 logits。逐步检查 Token、位置和微批行数。

| 对照 | 目录 | 三种调度各自的最大 Logits 相对 L2 | Top-1 分叉 |
| --- | --- | ---: | ---: |
| 原生 EP2 整批 vs 原生 EP2 微批 | b1 vs b2/d3/d4 | 0.46145% | 4/96 |
| 原生 EP2 微批 vs AFD 微批 | b2/d3/d4 vs a2/a3/a4 | 0 | 0/96 |
| 单卡整批 vs AFD 微批 | n1 vs a2/a3/a4 | 0.45513% | 4/96 |

原生侧使用 vLLM 0.34 自带 MoE、DeepEP HT 和 TritonExperts。单卡传 DBO 参数仍
执行整批。DP2 禁用 EP 的本机组合在 dispatch 抛出 NotImplementedError。启用 EP 后
原生微批预热遇到 DSA 元数据断言。仅在测试进程中用 GLM_NATIVE_UBATCHES=2/3/4
对齐索引缓冲区与 SM 预算。XBO 还扩展工作区、DeepEP HT 句柄和共享专家输出及事件槽。
详见 tests/gpu/stepmesh_native_ubatch.py。原生微批数据含这些调整，不能据此宣称未修改
的上游能直接运行。原生不加载 StepMesh。AFD 采用 F 端加权。实际启动脚本与环境
留在上述目录的 dp.sh、c3.sh、c4.sh、role.sh 和各自 driver 中。

预填充整批完全相同。解码首差出现在 L0 Attention。用 GLM_PROBE_PROJ=1 的 proj1
重跑原生整批，前两个投影分块与原值相同，单独切分 o_proj 输入为 6/4/3 行即精确
复现微批 L0 Attention 输出。L0 到 L3 Attention 最大相对 L2 依次为 0.03381%、
0.27476%、0.58937%、0.55930%。Top-8 集合未变。不同层误差不可相加。
各模式在第 2 解码步的行 6、8（从零起）发生选词变化，两张 A 重复。匹配微批布局时，
四层所有采集点、路由、聚合及 logits 一致，StepMesh 收发及 DeepEP Combine 重算通过。

独立单卡控制 keep1 使用 tests/gpu/keep_client.py 和 keep.py（保存在 211）。
轮换提示顺序，整批预填充后其余请求结束，只留首 6/4/3 行继续。检查对应行预填充
及 logits 完全一致后比较。单卡微批与 AFD 的加权专家行相同，单次 FP32 求和转 BF16
精确复现单卡 routed，先分区再合并精确复现 AFD。两者 routed 最大误差约 0.3037%，
第 2 解码步行 9 有分叉。单卡结果重复用于两个 DP，不增加独立样本数。
以上仅限固定前缀的四层对照，不构成全模型、自由生成或业务验收。

## 211 动态批次 CUDA Graph 回归

211 实测目录为 `/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/dyn-z1Npv1`。
`e4` 是 eager 基线，`trace4` 是含逐步重放记录的图模式，`strict.log` 为比较结果。
四层 GLM-5.3 BF16、2A4F、XBO4、原生 CUDA 显存缓冲区，未使用锁页替换夹具。
两张 A 卡均在 16 条请求时退出图重放，1 条使用单阶段图，7 条复用 8 条的图，
最后 12 条复用首批图。480 个位置的完整 logits 最大绝对误差为 0，
Top-1 为 480/480。两轮全部进程退出码为 0。

在同一个 vLLM 服务进程中改变连续批次的请求数。每个 DP 依次处理
12、4、8、16、1、7、12 条请求，首尾两个批次的 Token 不同。每个请求保留
一次预填充和三次强制解码。批次间等待上批完成，尚未模拟解码中的请求插入。

配方按微批数选择捕获尺寸，XBO3 使用 3、6、9、12，其他配置使用 4、8、12。
16 超出捕获范围。测试使用独立的 glmfixed 插件，A 端设置
`VLLM_PLUGINS=afd,glmfixed`，双端使用 `GLM_GRAPH_TRACE=1`、
`AFD_AGGREGATION=ffn` 和 `AFD_STAGES=4`。为每次运行新建空目录，
将 `GLM_FIXED_TRACE` 设为它的绝对路径。独立 F 服务无需加载 glmfixed。
分别以 `AFD_GRAPH_MAX_ROWS=0` 和 `128` 启动，保持服务其他参数一致。

```bash
# 每次服务启动后执行，传入该轮 GLM_FIXED_TRACE
python -m tests.gpu.stepmesh_serve_client "$GLM_FIXED_TRACE" --dynamic
# 在两轮服务都完成后执行
python -m tests.gpu.stepmesh_graph_compare "$EAGER_DIR" "$GRAPH_DIR" --dynamic
```

每个 batch-N 目录保存两张 A 卡的四步 logits 和重放事件。事件为图对象 ID、
收发边界数和累计重放次数。只在同一进程内比较 ID。比较器检查回退、恢复和
完整 logits，使用零容差。复查时先看对应的 batch-N 与解码步，再看 A/F 日志。

## StepMesh 分段 CUDA Graph（vLLM 0.34）

在四层 BF16 配方两端设置 `AFD_GRAPH_MAX_ROWS=128`、`AFD_AGGREGATION=ffn`，
`AFD_STAGES=1/2/3/4` 分别选择单阶段、DBO2、XBO3、XBO4。未设置行数或取 0
保留 eager。两端必须使用相同的容量和调度设置。配方指定
`FULL_DECODE_ONLY` 和多种捕获尺寸，实际是否命中由 V2 调度器决定。

- A 端在原生 capture 生命周期内拆图。每次 send/recv 都结束一段，保留输入和
  输出引用。捕获本身不发送控制消息或请求。重放依次执行计算段与实时通信，
  所以 DeepEP 1.2.1 能处理新路由，StepMesh 每次都推进请求序号。
- F 端的独立服务保留控制循环，每层每个 lane 在首次命中解码时预热并捕获专家计算。
  每次更新输入、权重和分组结束位置，补齐行归入最后一个专家，返回时裁去。
  单专家使用本地 ID 0。空请求跳过计算，超过图容量的请求走 eager。
  图数量受层数和 lane 数限制，首次命中有额外延迟，完整模型需要另测显存。
- 该模式只覆盖解码计算。预填充、动态 dispatch/combine、StepMesh 收发均在图外。
  V2 捕获工厂依赖 0.34 的模块接口，升级版本需重新验证。

### 固定批次回归

使用同布局的 eager 记录为基线。按原有的 `glmfixed` 测试插件和
`tests.gpu.stepmesh_serve_client` 启动方式，在捕获组设置 `GLM_GRAPH_TRACE=1`，
每次使用独立的 `GLM_FIXED_TRACE` 目录。禁用前缀缓存。不要挂载逐层 CPU 钩子。
保留同样的 12 条请求/DP 和三个强制解码 Token，在图外采集全量 logits。

```bash
python -m tests.gpu.stepmesh_graph_compare "$EAGER_DIR" "$GRAPH_DIR"
```

同时打开 `afd_plugin.connectors.gpu.stepmesh.graphs` 的 INFO 日志，检查
`StepMesh A graph replay` 的 boundaries 与微批数匹配（每个 MoE 层每微批两个），
以及 `StepMesh F graph replay`。仅对比输出无法排除全程 eager。

219 使用六张 H20、映射锁页内存、DeepEP 1.2.1 和 vLLM 0.34。记录根目录
`/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin`，以
`packing-DhCV7o/after_N` 对照 `graph-ArCtwr/hN`，N 依次取 1、2、3、4。
四种配置各比较 24 条请求 × 4 步 × 154880 词表，最大绝对误差均为 0，
Top-1 各 96/96。观察到 A 端对应 2、4、6、8 个边界，F 端分别记录
4、8、12、16 次首次重放。所有服务进程正常退出。前 3 组由临时脚本保存裸张量，
第 4 组使用仓库的字典格式，比较器兼容两者。锁页映射由 219 测试夹具
`bench219.py` 注入。此结果限于四层模型和固定请求，未测试 GDR、整模型及长稳负载。

## 219 权重批量打包（2026-12-27）

[手动调试指南](STEPMESH_TOKEN_DEBUG.md)介绍了如何离线查看 DeepEP 的来源行、F 端
expert_map、权重和 Combine。测试与日志保存在
`/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/packing-DhCV7o`。
`token_debug.zip` 是精简的 DBO2 解码样本，`packing219.zip` 包含两版协议、启动脚本、采集器、
日志、逐微批计时和校验结果。完整张量保留在 219。

在 904bbbb 基础上只调整 F 端加权请求的权重尾部写入。每个 A 向两个 F 发送。
旧版对每个专家调用 copy_，新版在检查槽大小、类型和设备后，按 F 将权重一次
`torch.cat(weights, out=trailer)` 写入已注册槽。空 peer 跳过写入，保持原有行序、帧格式和字节数。
这是一条 PyTorch 拼接操作，不假设特定设备只发射一个 CUDA kernel。

沿用下节六卡环境、模型、输入和计时口径。两版均使用相同的扩展采集器和映射锁页内存。
依次跑 before_1、after_1、after_2、before_2、before_3、after_3、after_4、before_4。
每组预热后 40 个 decode 步，剔除前 8 步。每个模式各有 64 × 阶段数个微批样本。
独立打包实验在一张 H20 上使用真实路由分段，两种实现交错运行，除去隐藏向量拷贝和 RDMA，
统计两个目标 F 的权重写入及 CUDA 同步耗时。下表每格为旧版 → 新版的中位数，末列除外。

| 调度 | 独立打包 µs | submit ms | submit 至 collect 结束 ms | Dispatch 至 Combine 结束 ms | 路径 P95 ms |
| --- | --- | --- | --- | --- | --- |
| Eager | 306.58 → 112.39 | 0.945 → 0.728 | 5.42 → 4.98 | 14.17 → 13.28 | 30.63 → 25.26 |
| DBO2 | 305.81 → 110.88 | 2.372 → 1.862 | 22.20 → 21.64 | 49.03 → 42.82 | 62.82 → 59.83 |
| XBO3 | 303.87 → 110.62 | 2.375 → 1.877 | 44.60 → 43.67 | 64.02 → 63.43 | 94.55 → 94.58 |
| XBO4 | 303.74 → 110.69 | 2.371 → 1.891 | 74.55 → 76.43 | 96.99 → 95.94 | 131.38 → 129.32 |

独立打包和 submit 的中位数均下降。submit 到 collect 包含 F 计算及微批间的等待，XBO4 在该区间
增加约 1.88 ms。每组只启动一次服务，不能将路径波动全部归因于打包，也不能直接推算吞吐。

每种调度两版均检查 1920 条路由。四组直接逐元素对比合计 1640 次张量检查均通过，
包括 F 端输入、实际权重和全局 ID、专家输出、局部累加、Combine 和完整 logits。
相对原生整批，Eager 两版的峰值 logits 相对 L2 均为 0.3301%，argmax 差 0/96；
DBO2、XBO3、XBO4 两版各为 0.4551%，差 4/96。所有 32 个请求均返回 HTTP 200。
before_1、after_1、before_4 在停机信号后各记录一次 EngineDeadError，所有角色退出码均为 0。

## 219 六卡聚合对照（2026-12-27）

本轮使用 afd-plugin `904bbbb`，保留生产实现，测试进程单独替换 Slot 的分配方式。
219 的 vLLM 0.34 容器加载迁移自 211 的 DeepEP 1.2.1 和 StepMesh smfix。
H20 的 1、6 跑 A，2–5 跑 F，7 单独跑原生模型。每次启动前检查 nvidia-smi。
CUDA 显存 ibv_reg_mr 返回 errno 14，锁页内存注册通过。采用 CUDA 可见的映射锁页内存，
两组 StepMesh 均在 eth6 上运行 ibverbs，测试进程设置 NCCL_NVLS_ENABLE=0。未使用 GDR。
服务端使用四层 BF16 真实模型和 TritonExperts。每 F 64 个专家，EP2、Top-8、TP1。
每组单独启动，先采集数值，再关闭逐张量采集，另发一批请求计时。

### 数值验收

两个 A 使用相同的 12 条七 token 提示，保存原始 logits 后强制相同的三个解码前缀。
共 240 个位置、1920 条路由、96 行 154880 维 logits。按整批原生 vLLM 对齐；
下表百分比为最大逐行相对 L2，三列顺序均为 attention / ffn / ffn_precise。

| 调度 | 最高 Routed 相对误差 | 最高 Logits 相对误差 | argmax 分叉 / 96 |
| --- | --- | --- | --- |
| Eager | 0.3870% / 0.3081% / 0.0107% | 0.3333% / 0.3301% / 0% | 0 / 0 / 0 |
| DBO2、XBO3、XBO4 各自 | 0.4656% / 0.4647% / 0.4207% | 0.4560% / 0.4551% / 0.4631% | 4 / 4 / 6 |

12 组均通过 Top-8 集合、Dispatch、StepMesh 双向传输、加权请求尾部（适用时）、
分区和 Combine 回放检查。Eager 的两种 F 端方案与原生加权专家输出逐元素一致。
每个 DP 重复相同提示，分叉不代表独立样本。固定前缀也不能代替自由生成验收。

额外控制组将 DBO2 实测 L3 MLP 输入和残差送入同机原生 vLLM，逐元素核对 XBO3/4 的对应输入、
残差和共享输出。此时 DBO2 三方案的最高 Routed 误差为 0.3870% / 0.3037% / 0.0165%，
XBO3/4 为 0.3870% / 0.3037% / 0.0189%。高精度的 Logits 误差分别降至 0% 和 0.0150%。
XBO3/4 与整批重放的路由权重仍有 1.82e-7 的相对 L2 差异。实际 GPU 分叉均在解码第 2 步，
每个 DP 的 0 基行号分别为 {0, 8}、{6, 8}、{6, 8, 9}。两种常规方案分叉数一样，分叉行不同。

### 计时口径

固定 12 条请求/DP，采样输出按相同的三 token 序列循环。一次 prefill 后解码 40 步，
丢弃前 8 步，保留两张 A 各 32 步的实际微批。每组 64 × 阶段数个样本。
CUDA Event 记录在各自的 stage stream。每个微批的路径从 Dispatch 开始直到 Combine 结束。
StepMesh 区间从 submit 开始至 collect 结束，包括打包、传输、F 端计算和微批交错等待。
Combine 包含本地加权或累加、DeepEP 调用及拷回。并行区间彼此重叠，
不可相加或换算为端到端吞吐。每组只有一次服务进程样本，未测量长期波动。

| 调度 | StepMesh 区间 P50 (ms) | Combine P50 (ms) | 整条路径 P50 (ms) | 整条路径 P95 (ms) |
| --- | --- | --- | --- | --- |
| Eager | 4.83 / 5.15 / 4.89 | 2.61 / 1.92 / 1.91 | 13.38 / 13.28 / 12.39 | 53.53 / 24.06 / 25.78 |
| DBO2 | 23.05 / 24.47 / 22.89 | 5.73 / 3.91 / 4.60 | 45.55 / 45.45 / 49.29 | 59.28 / 62.06 / 59.78 |
| XBO3 | 44.58 / 44.80 / 45.65 | 5.84 / 3.96 / 4.61 | 66.16 / 64.65 / 66.05 | 93.76 / 95.30 / 96.18 |
| XBO4 | 66.77 / 63.80 / 66.52 | 5.88 / 3.95 / 4.56 | 90.09 / 85.08 / 88.30 | 127.40 / 130.30 / 129.80 |

### 独立 StepMesh 回环

按实际 decode 的 3 个位置、两个 A 和每微批的 F 行数重放。两个对端并发，预分配帧，
F 收到后拷贝并返回相同长度的 BF16 数据部分，不执行专家计算。帧填充为可核对的模式字节。
每种尺寸交替测试两种布局 10 轮，丢弃前 2 轮。计时包含两次 push_pull、wait、F 拷贝与 CUDA 同步。
ffn 和 ffn_precise 的 StepMesh 布局相同。结果属于回环往返，未扣除软件开销。

| 请求尺寸分组 | 每种帧样本 | 原始帧 P50 / P95 (µs) | 带权帧 P50 / P95 (µs) |
| --- | ---: | ---: | ---: |
| Eager | 48 | 281.74 / 419.03 | 287.06 / 418.70 |
| DBO2 | 96 | 170.52 / 272.25 | 168.24 / 232.83 |
| XBO3 | 144 | 121.02 / 163.13 | 120.23 / 164.56 |
| XBO4 | 192 | 101.79 / 133.94 | 101.74 / 125.28 |

每份有效权重 4 字节，每组固定数值请求共增加 7680 字节。微批模式下 ffn 的 submit 中位时间
约增加 0.8 ms，Combine 中位时间约缩短 1.8–2.0 ms。建议优先评估一次性打包连续权重，
保留 attention 为默认值，ffn_precise 用于诊断。完整数据保存在 219 的
`/data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/precision-E7GeuO`。
原始 e4 是 Eager attention，其他目录名为聚合方式加下划线和阶段数。

所有 12 组的 48 个请求均返回 HTTP 200，测试进程退出码均为 0。
attention_3、attention_4 各有一条 API 进程 EngineDeadError，均位于收到停机信号之后。
启动排障和独立回环的首次失败未计入数据。回环重试时先启动 scheduler，其他角色延迟 3 秒初始化。
各组 report.json、time0.json、time1.json 以及汇总 CSV 和计时脚本归档在 precision219.zip。

## 专家聚合精度实验（211，2026-12-27）

四层 GLM-5.3、BF16、2A4F、每 F 64 个专家。保留默认 attention。
本轮 8 张 H20 全部启用 MIG，现有 0.34 容器无法初始化 CUDA。
以下结果来自上次六卡实验留下的真实张量、211 上的 CPU 回放和帧编解码。
新模式的 F 端内核、DeepEP 重复使用 handle、非对称 RDMA 实传、耗时和吞吐仍待 GPU 验证。

### 开关与数据流

在 A/F 启动前设置相同的 `AFD_AGGREGATION`，启动脚本将其传入
`connector_extra_config.aggregation`，TCPStore 在注册 RDMA 前核对各进程的选择。

| 模式 | 专家权重应用位置 | 跨 A 聚合 |
| --- | --- | --- |
| attention | F 传回未加权 BF16，A 按 FP32 权重相乘 | FP32 局部累加，转 BF16 后 Combine 一次 |
| ffn | FP32 权重随请求发送，传入 RoutedRows.topk_weights，A 不再乘权重 | 同上 |
| ffn_precise | 同 ffn | EP2 诊断模式，每个 owner 的高位和残差分别执行 Combine，共四次 |

加权请求的布局为原始头部、连续 BF16 隐藏向量、连续 FP32 权重。权重与专家分段内的行一一对应。
回包仍使用原始宽度。空 peer 只发送头部。两侧按最大请求注册稳定槽，预热覆盖完整请求和响应。
每槽额外预留 4 × capacity 字节。当前默认容量为 4096 行，每个 lane 每 A 多 64 KiB，每 F 多 32 KiB。
实际模型使用 vLLM 0.34 TritonExperts 时，GEMM2 在写入 BF16 前应用权重。旧 TokenCheck 假定未加权回包，
新模式请使用下文的 fixed 采集器和审计器，审计器会检查权重尾部、各次 Combine 输入和最终重算。

高精度模式令 H = BF16(S)，L = BF16(S - FP32(H))。S 是 owner 的 FP32 局部和。
每次只有一个 owner 发送非零平面，另一侧发送零。源 A 在 FP32 中复原两份 H + L 再求和，最后转 BF16。
L 本身有舍入，不能保证与原生逐元素相等。四次调用的代价较高，仅建议用于误差定位。

### 结果与解释

对每个微批按专家 ID 对齐。先要求原生同输入的未加权结果和 F 输出完全相同，
再使用原生 GEMM2 采集的加权结果作为新 F 输出的估计。Eager 与 DBO2 的权重完全匹配。
XBO3/4 复用 DBO2 同输入控制组，权重最大相对 L2 偏差 1.82e-7，结果属于近似估计。
每行三个数依次对应 attention、ffn、ffn_precise。误差为最大逐向量相对 L2，包含 prefill。

| 批次 | 同一 MoE 输入的 Routed 误差 | 对原生整批的 Routed 误差 | 对原生整批的完整 Logits 误差 | argmax 分叉 / 48 |
| --- | --- | --- | --- | --- |
| Eager | 0.3870% / 0.3081% / 0.0107% | 0.3870% / 0.3081% / 0.0107% | 0.3332% / 0.3302% / 0% | 0 / 0 / 0 |
| DBO2 | 0.3870% / 0.3037% / 0.0165% | 0.4656% / 0.4647% / 0.4207% | 0.4559% / 0.4539% / 0.4631% | 2 / 2 / 3 |
| XBO3、XBO4 各自 | 0.3870% / 0.3037% / 0.0165% | 0.4656% / 0.4647% / 0.4207% | 0.4559% / 0.4539% / 0.4631% | 2 / 2 / 3 |

Logits 只计算 DP0 的 12 条提示 × 4 个位置，使用真实 BF16 Norm 和 LM Head 在 CPU 计算 154880 维输出。
原方案重算的 final_norm 与原始采集完全一致。原生整批 CPU 头与 GPU Logits 最大相对 L2 差 0.02084%。
表内 Logits 均对同一个 CPU 头比较。聚合误差较小也可能改变与上游舍入误差的抵消关系。

### 通信量

每种模式均有 1920 条路由。使用生产 Slot 编解码器在 CPU 打包并校验每个请求和权重，回包按相同尺寸打包。
下表为两张 A 合计的 StepMesh 双向帧字节数，含每帧 576 字节头部，不含预热和网络协议开销。

| 批次 | attention | ffn 或 ffn_precise | 增量 |
| --- | ---: | ---: | ---: |
| Eager | 47,204,352 | 47,212,032 | 7,680 |
| DBO2 | 47,218,176 | 47,225,856 | 7,680 |
| XBO3 | 47,232,000 | 47,239,680 | 7,680 |
| XBO4 | 47,245,824 | 47,253,504 | 7,680 |

每条路由增加 4 字节，双向帧增加约 0.0163%，无新增 StepMesh 请求。DeepEP Dispatch 不变。
各模式的 Combine 逻辑输入合计从 5,873,664 字节（attention、ffn）变为 23,494,656 字节（ffn_precise）。
这包含本地行及零平面，不等同实测 NVLink 流量。额外拷贝与四次集合通信的延迟尚未测量。

### 复现与待验收

```bash
# 使用下节固定采集的原方案目录。输出四行 JSON，按 e、b2、b3、b4 排列。
CUDA_VISIBLE_DEVICES="" python3 -m tests.gpu.stepmesh_precision_replay "$root" \
  --bf16 "$MODEL_PATH" > precision.jsonl
# GPU 恢复后，在下节固定采集步骤中，分别对三个模式启动所有 A/F 角色。
export AFD_AGGREGATION=ffn
export AFD_STAGES=2
```

原始 CPU 报告保存在 211 的 phase2-XoGiOZ/prec-6uxZHA/validate.jsonl。
dp0_head 记录在每个 step 的最后一条记录上。实传验证应保留旧 e 目录作为基线，
新模式另取目录名，例如 ffn-b2。采集时各进程共享新目录，离线运行
`python3 -m tests.gpu.stepmesh_serve_audit "$root" ffn-b2 2`。
延迟测试需关闭采集，预热后分别测量打包、StepMesh 往返、Combine 和整步耗时。

## DBO 和 XBO 正式服务回归

分支 `feature/stepmesh-dbo-xbo` 基于两个 Fork 合并后的 develop（afd-plugin
`c7b6999`，StepMesh `1c5a801`）。仍为四层 BF16、TP1、2A4F、256 个专家、Top-8。
本阶段沿用原有的定向通信协议，StepMesh C++ 扩展无需为微批额外修改。

### 启动与观测

在上文 2A4F 启动命令之前，给 A 和 F 设置**同一个** `AFD_STAGES`。
默认 1。每种模式重新启动两个 scheduler 和 A/F，等待所有进程 ready。先检查显存与端口。
脚本为小规模功能验证设置了较低的 decode 阈值，不代表生产调优建议。

| AFD_STAGES | 参数 | 每进程 Lane 数 | 每个 A 最大序列数 |
| --- | --- | ---: | ---: |
| 1 | 单阶段 Eager | 1 | 2 |
| 2 | `--enable-dbo` | 2 | 16 |
| 3 | `--ubatch-size 3` | 3 | 16 |
| 4 | `--ubatch-size 4` | 4 | 16 |

微批模式用 `--dbo-decode-token-threshold` 指定最小解码 token 数，等于阶段数。
Prefill 阈值 1024 大于调度上限 256。所有模式都强制 Eager，未启用 CUDA Graph。
vLLM 0.34 的 GPU Worker 仅根据 enable_dbo 分配工作区，XBO3 预热时曾在
`indexer_topk` 触发 `IndexError`。StepMesh A 在模型构造前按实际微批数重建空工作区，
保留 vLLM 原有的 lane 数和内存池上下文。F 原本就按阶段数初始化。

F 的 `/status` 中 `completed_steps_N_stages` 表示实际完成的 N 阶段步数，缺失表示 0。
`num_lanes` 仅说明已分配的容量。计数含预热和 DP 对齐的空步，不能解释为用户请求数。
测试客户端在每次请求前后轮询四个 F，要求连续两次计数不变且各 rank 一致。
然后比较增量，要求两个大批次都实际拆分，中间的单请求只走单阶段。

### 复现

使用独占的测试端口，确保没有其他客户端。原生服务监听 29400，A 监听 29401，
两者模型名均为 `glm4l`。关闭逐层采集插件，先生成基线，再用同一 workload 比较。
两类请求均按 24、1、24 条序列发送，每条贪心解码 4 个 token。文件名必须未被占用。

```bash
tool=tests/gpu/stepmesh_serve_ubatch.py
# 原生服务。实测 mixed 基线 max-num-seqs=2，control 基线为 16。
python3 "$tool" native-mixed.json
python3 "$tool" native-control.json --control
# 启动对应 A/F 服务后执行，AFD_STAGES 依次使用 2、3、4。
python3 "$tool" "control-$AFD_STAGES.json" --stages "$AFD_STAGES" \
  --reference native-control.json --control
python3 "$tool" "mixed-$AFD_STAGES.json" --stages "$AFD_STAGES" \
  --reference native-mixed.json
```

mixed 使用前文 P、Q 和四次拼接的 P。control 只用 Q 和四次拼接的 P。
客户端按 choice.index 对齐。任一生成序列分叉都会返回非零，记录首处分叉和原生是否并列，
不再对已经不同的上下文比较后续 logprob。该测试不验证实际 GPU 内核并行度或加速比。

### 211 实测（2026-12-26）

H20，vLLM 0.34。A 使用 1、6，F 使用 2–5，原生基线在 7。
在 `phase2-XoGiOZ` 下保留了 dboref、ref16、eager16、stableRef 和下表各轮 JSON 及客户端日志。
原生对照用 max-num-seqs=2 的 dboref（mixed）和 16 的 stableRef（control）。
复测时每组先跑 mixed，再跑 control。相同前缀的所选 token 最大 logprob 绝对差小于 0.063。

| 轮次 | mixed 完全一致 | mixed 各 F 拆分步数 | control 完全一致 | control 各 F 拆分步数 |
| --- | ---: | --- | ---: | --- |
| DBO2 dbo2b | 47/49 | 3、0、3 | 49/49 | 3、0、3 |
| XBO3 xbo3d | 48/49 | 3、0、3 | 49/49 | 3、0、3 |
| XBO4 xbo4a | 46/49 | 3、0、2 | 49/49 | 3、0、3 |

每种模式四个 F 统计一致。初测 dbo1 为 34/49，xbo3c 为 45/49。
所有 mixed 分叉都发生在 P 的第三个生成位置，原生 dboref 对 41254 和 78995 给出相同最高分，
候选选择 78995。只把原生 max-num-seqs 调到 16 后也有 21/49 条分叉，单阶段 AFD 上限 16 时
为 0/49 条分叉。该结果证明原生调度也会改变并列附近的选词，但未定位全部数值差异。
严格逐序列验收仍未通过，不应使用 control 代替 mixed。后续固定批次对照见下节。
本轮没有验证 CUDA Graph、性能收益或所有专家覆盖。容器相关单测 405 项通过。

### 固定输入逐微批对照（211，2026-12-26）

沿用 2A4F 和第 7 卡原生基线。四层模型含三层 Dense 和一层 MoE。
两个 DP 各按相同顺序输入 12 条七 token 提示，最后一位从 13 到 24。
每步先保存原始 154880 维 logits，再强制采样前缀 98558、100324、41254。
step 0 是整批 prefill，step 1–3 是 decode。各 DP 的解码按 12、6+6、4+4+4 或 3+3+3+3 分组。
因此每种模式检查 240 个位置、1920 条专家路由、96 行 logits（含 72 行 decode）。
两个 DP 重复使用同一批输入，数值完全相同的副本不能用来检测互换。

[逐微批明细](stepmesh_glm53_fixed.csv)按 step、stage、DP 列出 68 条记录。
各列为相对原生整批的最大逐行相对 L2，单位 ppm，取整。专家按 ID 对齐后逐向量计算。
下表是所有步骤的峰值。翻转数只统计 decode，prefill 无翻转。

| 模式 | L0 Attention | Top-8 权重 | 未加权专家 | Routed/Combine | 完整 logits | argmax 翻转 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| e | 0 | 0 | 0 | 0.3870% | 0.3333% | 0/72 |
| b2 | 0.0338% | 0.0201% | 0.8047% | 0.4656% | 0.4560% | 4/72 |
| b3 | 0.0338% | 0.0201% | 0.8047% | 0.4696% | 0.4669% | 4/72 |
| b4 | 0.0338% | 0.0201% | 0.8047% | 0.4696% | 0.4669% | 4/72 |

1. 各模式 Top-8 专家集合一致。逐专家校验 Dispatch 的输入及权重、A→F 和 F→A 的有效行、
   分区累加和 DeepEP Combine 重算，均逐元素相等。这里重算使用实际 F 输出。
2. 用原生第 0 层的相同输入分别按 6、4、3 行重跑各投影。前两个投影与整批一致，
   单独改变 o_proj 批量即可逐元素复现每个微批的 L0 Attention 输出。
   这定位了首个差异，后续各层还可能引入独立舍入误差。
3. 原生 GEMM2 用单位权重旁路重跑以取得未加权结果，原始 logits 与关闭旁路完全一致。
   把 b2 的 L3 MLP 输入和残差送回原生模型，核对 b2/b3/b4 同位置输入，
   未加权专家与共享输出均逐元素相等。b3/b4 路由权重最大相对 L2 约 1.82e-7。
   此时 routed 和 logits 仍分别相差最多 0.3763% 和 0.2327%（decode）。
4. 整批 Eager 首差在 routed。原生按专家加权后落 BF16 再求和，F 返回未加权 BF16，
   A 以 FP32 加权并按 owner 累加，转 BF16 后再跨 owner 合并。
   Eager 的单次 FP32 加权求和与实际分区聚合相差最多 0.2986%。各误差不可简单相加。
5. 三种微批模式都在 step 2 的行 0、8（从 0 起）翻转，每行在两个 DP 各一次。
   行 0 的 41254/78995 从 6.78125/6.78125 变成 6.75/6.78125。
   行 8 的 41254/66873 从 6.65625/6.65625 变成 6.65625/6.6875。
   同输入原生 MoE 回放仍保留行 8 的翻转，行 0 恢复并列，另有行 6、9 变化。
   上游批量和下游聚合都会影响临界选词。严格 argmax 一致性未通过。

### 固定批次复现

仅限隔离测试进程。采集会阻塞等待完整批次、复制张量到 CPU 并改写采样输入，
不能用于性能测量。沿用下文的容器、权重、RDMA 和插件环境。每轮使用新目录，
服务及客户端必须看到同一路径。先检查 nvidia-smi 和端口。以下在仓库根目录执行。

```bash
umask 077
root=$(mktemp -d "$PWD/fixed-XXXXXX")
export PYTHONPATH="$PWD:$root:${PYTHONPATH:-}"
mkdir "$root/glmfixed-1.dist-info"
printf 'Name: glmfixed\nVersion: 1\n' > "$root/glmfixed-1.dist-info/METADATA"
printf '[vllm.general_plugins]\nglmfixed = tests.gpu.stepmesh_serve_fixed:register\n' > "$root/glmfixed-1.dist-info/entry_points.txt"
sed 's/--max-num-seqs "$max_seqs"/--max-num-seqs 16/;s/-m afd_plugin.ffn_faas serve/-m tests.gpu.stepmesh_serve_fixed serve/;s/--port 29401/--port 29401 --no-enable-prefix-caching/' \
  recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh > "$root/serve.sh"
```

每轮设置 `export GLM_FIXED_TRACE="$root/$d"` 并创建该目录。服务 ready 后在同环境的另一终端运行
`python3 -m tests.gpu.stepmesh_serve_client "$GLM_FIXED_TRACE"`，按表追加参数。
一轮结束后关闭本轮服务，再开始下一轮。每轮清除上一轮的 GLM_NO_SHADOW、GLM_REPLAY_FROM。

| d | 服务设置 | 客户端附加参数 |
| --- | --- | --- |
| n | 原生，GLM_NO_SHADOW=1 | --native |
| nr | 原生，启用单位权重旁路 | --native |
| chunks | 原生，九组小批次，包括小批次 prefill，仅作辅助对照 | --native --chunks |
| e、b2、b3、b4 | 分别 export AFD_STAGES=1、2、3、4 | 无 |
| same | 原生，export GLM_REPLAY_FROM="$root/b2" | --native |

```bash
# 原生轮次
CUDA_VISIBLE_DEVICES=7 VLLM_PLUGINS=glmfixed vllm serve "$MODEL_PATH" \
  --served-model-name glm4l --dtype bfloat16 --enforce-eager --max-model-len 256 \
  --max-num-seqs 16 --max-num-batched-tokens 256 --no-enable-prefix-caching \
  --kv-cache-memory-bytes 536870912 --host 127.0.0.1 --port 29400

# AFD 轮次，在四个终端依次启动，使用相同的环境变量
export A_GPUS=1,6 F_GPUS=2,3,4,5
bash "$root/serve.sh" scheduler0
bash "$root/serve.sh" scheduler1
VLLM_PLUGINS=afd bash "$root/serve.sh" ffn
VLLM_PLUGINS=afd,glmfixed bash "$root/serve.sh" attention

# 全部采集完毕后离线分析
for s in 1 2 3 4; do
  d=b$s
  if [ "$s" = 1 ]; then d=e; fi
  python3 -m tests.gpu.stepmesh_serve_audit "$root" "$d" "$s" > "$root/$d/audit.json"
done
```

审计器对布局、传输和重算不一致抛错。数值字段依次为最大逐行相对 L2、最大绝对差和不同元素数。
routes 与 argmax 是计数，需另行判断，退出码 0 不代表逐 token 一致。same 目录存在时自动检查回放。
原始张量留在 211 的 phase2-XoGiOZ/fixed 下，含回放的报告为 b2、b3、b4 下的 replay.json。

## 第二阶段实测（2026-12-26）

测试基于 afd-plugin `b9846d9` 与 StepMesh `567816d`，两边均包含本次工作区修正。
211 私有工作目录为 `afd-plugin/phase2-XoGiOZ`。保留了两轮失败日志、独立构建目录
`smfix`、请求脚本 `client.py` 和三轮输出。实机先应用等效补丁，随后在本地将 rank 计算整理进 Layout。

- vLLM 0.34、DeepEP 1.2.1（73b6ea4）、单机 BF16 Eager、TP1、DP2/EP2。
  A 使用 GPU 1、6，F 使用 2–5。原生对照在 GPU 7 关闭插件，使用相同四层权重。
  本机设置 `NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1`，StepMesh 仍使用 ibverbs。
- 第一轮 scheduler 在 van.cc 检查连续 rank 时退出。StartPS 使用
  `group_size * node_rank + gpu + offset`。每进程一个实例，令 offset 等于可见设备序号的相反数，保持每组 F 为 0、1。
- 第二轮非零设备的接收张量被标成 cuda:0。重新编译 StepMesh，让 AFTensorServer 通过
  STEPMESH_GPU 设置 CUDA 设备，Postoffice 查询和退出屏障使用实例编号。需要两个仓库的修正同时生效。
- 第三轮四个 F 均报告 ready 和 stepmesh_paired，专家范围依次为 0–63、64–127、128–191、192–255，
  使用 TritonExperts。容器内相关单测 306 项通过（full.log）。

### 可复现的输出对照

向 `/v1/completions` 依次发送 P、[Q, P 重复拼接 4 次]、P。
P 为 `[3973,279,1156,71664,6203,6193,13]`，Q 为 `[42,47,110,300,504]`。
使用 `temperature=0, max_tokens=4, ignore_eos=true, logprobs=5, return_token_ids=true`。
按 choice.index 排序，比较生成 ID 和对应的 token_logprobs。

| 输入 | 原生与 AFD 共同生成的 token ID | 最大绝对 logprob 差 |
| --- | --- | --- |
| P（含末次重放） | 98558, 100324, 41254, 97160 | 0.030477 |
| Q | 128222, 143962, 83897, 291 | 0.041316 |
| P × 4 | 20259, 35961, 96977, 50670 | 0.000383 |

首轮 16/16 一致，再用两个并发客户端重放相同请求，累计 48/48 一致。
`afd.json`、`repeat1.json`、`repeat2.json` 的 SHA-256 相同。
四个 F 的 completed_batches 从 19 增至 51。该计数包含服务内部批次。
样例只覆盖三种输入，尚未逐层比较路由、共享专家、合并结果或完整 logits。

### 初次退出失败记录

向 A 启动进程组发送 TERM 后，F 在 control.py 的 store.check 遇到 DistNetworkError，
四个接收线程报告失败，torchrun 退出码 1。两个 scheduler 和一个 A Worker 需要额外清理。
已核实测试显存释放。

### 第二阶段停机回归

正常停机时，先停止新请求，向 `vllm serve` 的主进程发送 SIGTERM。保留 F 与两个
scheduler，等待它们自行退出。避免同时向全组发信号，尤其不要提前停掉 TCPStore 所在的 A0。

1. F 在完成配对后登记接收端。A0 在最后一步之后，用每个已登记 F 的下一个 step 键发送结束标记。
2. F 按顺序读完元数据并确认结束。只有明确的结束标记或本地取消才算正常退出，意外断连仍上报失败。
3. A0 最多等待 5 秒收齐确认，随后各组进入 StepMesh 退出屏障，A 释放 DeepEP。该超时只覆盖控制面确认。
4. 启动脚本给 vLLM 30 秒处理停机，Worker 默认留 15 秒清理，可用 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` 覆盖。

两轮在 211 使用相同端口运行。首轮四个启动进程均退出 0，但 Worker 超过默认 5 秒，
触发了额外 TERM。改为 15 秒后，第二轮两个执行器均记录 `all workers exited gracefully`。
四个 F 各完成 35 批，均为 `stopped` 和 `resources_released=true`。A、torchrun 和两个
scheduler 退出码均为 0，监听端口和测试显存全部释放。两次结果与修复前的 AFD 输出文件哈希相同。
启动时两个短超时 HTTP 探针断开，状态接口回包记录 BrokenPipeError，后续状态查询正常。

容器 388 项单测通过，覆盖末批排空、本地取消、控制面异常断连。实机正常停机在请求完成后触发，
尚未验证运行中强制断连、卡死的 RDMA 请求或带在途请求的停机。后续还需逐层对照、DBO2、XBO3/4 和 CUDA Graph 验证。

### 第二阶段逐层对照（vLLM 0.34，Eager）

验证工具仅在测试进程启用。它会将中间张量复制到 CPU，改变执行时序，不能用于性能测量。
单独启动原生与 AFD 服务，每个服务只发一个指定请求，使用新的空目录，使用冷启动、无缓存命中的单请求和 Eager 模式。
只给原生服务和 A 端配置采集器，F 端与 scheduler 沿用上文启动脚本。以下命令在仓库根目录执行。

```bash
umask 077
TRACE_ROOT=$(mktemp -d)
export TRACE_ROOT
mkdir "$TRACE_ROOT/glm_trace-0.1.dist-info"
printf 'Name: glm-trace\nVersion: 0.1\n' > "$TRACE_ROOT/glm_trace-0.1.dist-info/METADATA"
printf '[vllm.general_plugins]\nglmtrace = tests.gpu.stepmesh_serve_trace:register\n' \
  > "$TRACE_ROOT/glm_trace-0.1.dist-info/entry_points.txt"
export PYTHONPATH="$TRACE_ROOT:$PWD:${PYTHONPATH:-}"
export GLM_TRACE_PROMPT=3973,279,1156,71664,6203,6193,13
export GLM_TRACE_STEPS=4
# 两个服务在不同终端启动，沿用同一 TRACE_ROOT、PYTHONPATH 和输入配置。
CUDA_VISIBLE_DEVICES="$BASE_GPU" GLM_TRACE_DIR="$TRACE_ROOT/native" VLLM_PLUGINS=glmtrace \
  vllm serve "$MODEL_PATH" --served-model-name glm4l --host 127.0.0.1 --port 29400 \
  --dtype bfloat16 --enforce-eager --max-model-len 256 --max-num-seqs 2 \
  --max-num-batched-tokens 256 --no-enable-prefix-caching --kv-cache-memory-bytes 536870912
GLM_TRACE_DIR="$TRACE_ROOT/afd" VLLM_PLUGINS=afd,glmtrace \
  bash recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh attention

for port in 29400 29401; do
  curl -fsS "http://127.0.0.1:$port/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"glm4l\",\"prompt\":[$GLM_TRACE_PROMPT],\"max_tokens\":4,\"temperature\":0,\"ignore_eos\":true,\"logprobs\":5,\"return_token_ids\":true}"
done
python3 -m tests.gpu.stepmesh_serve_compare "$TRACE_ROOT/native" "$TRACE_ROOT/afd" \
  > "$TRACE_ROOT/report.json"
```

采集器与 vLLM 0.34 的 NVIDIA DSA 模型类和 MoERunner 私有接口绑定。每个请求捕获一次 prefill
和三次 decode。每次对照 27 个节点，校验输入 ID 和位置，再按全局专家 ID 对齐 Top-8 权重。
权重容差沿用单层回放标准，其他浮点张量沿用最大逐 token 相对 L2 ≤ 2% 作为本次筛查阈值。
logits 覆盖每步用于采样的完整 154880 维向量，额外要求 argmax 相同。检查失败返回非零。

实测基于 afd-plugin `8f39dea` 加测试脚本、StepMesh `ca9f005` 的多卡修复。
在 211 的 `phase2-XoGiOZ` 目录中，n1/a1 为 P，n2/a2 为 P 拼接 4 次，
结果为 `a1.report` 和 `a2.report`。两次均为冷启动。8 个前向步骤 × 27 个节点全部通过。
总计 35 个 prefill 位置、6 个 decode 位置，328 条路由命中 84 个不同专家。
按 F0–F3 的专家归属统计，分别有 82、58、102、86 条路由。

| 观测节点 | 两轮最大逐 token 相对 L2 |
| --- | ---: |
| 0–2 层各采集点、3 层 Attention、MoE 输入、Gate、共享专家、残差 | 0 |
| Top-8 权重（按专家 ID 对齐，ID 集合全部相同） | 0 |
| 路由专家聚合结果 | 0.37607% |
| 第 3 层 MoE 输出 | 0.34408% |
| 最终归一化 | 0.18794% |
| 完整 logits | 0.22455% |

8 个生成 token 均与原生相同。首个可见差异在 MoERunner 返回的路由专家聚合张量。
此处已包含 F 内核、回传、加权和 combine，尚不能据此判定由哪一步引入误差。
本次没有逐个比对 F 端中间张量，也未覆盖所有专家、并发或微批。
两轮停机所有角色均退出 0。Windows CPU 上 StepMesh 相关 90 项单测通过。

## 第一阶段：复用官方 GLM 与独立 FFN Service

功能分支 `feature/stepmesh-ffn-service` 从 `develop@83936ae` 分出。合入
[#759](https://github.com/vllm-project/afd-plugin/pull/759) 和
[#761](https://github.com/vllm-project/afd-plugin/pull/761) 至 `2552e50`，包含前置 #754。
多卡服务需重新编译 [StepMesh ca9f005](https://github.com/yekong55/StepMesh/tree/ca9f0050b30a21ad370bc69d5a29d0b880aa2392) 或包含该修复的版本。
早期单层实验和下文的实机记录使用不同版本，不能代替正式服务验收。

```mermaid
flowchart LR
    A[vllm serve / DP2] --> D[原生 GLM DSA 及 Gate]
    D --> S[共享专家]
    D --> E[DeepEP dispatch / EP2]
    E --> P[StepMesh 按 F 分组]
    P --> F[ffn_faas / 4 个 F 进程]
    F --> K[原生 LayerExperts]
    K --> R[StepMesh 回传]
    R --> C[代理 A 加权和 DeepEP combine]
    S --> O[合并输出]
    C --> O
```

### 实现边界

| 环节 | 复用上游 | 本项目维护 |
| --- | --- | --- |
| 模型 | CUDA 使用 deepseek_v32 的原生 DSA、Indexer、Gate、共享专家和角色过滤，NPU 沿用 V2 | 允许 StepMesh 走 routed 接口。当前只接收解码后的 BF16，禁止 MTP 和 CUDA Graph |
| 专家 | AFDFFNExpertsModel、vLLM 加载器和 FFNRoutedExperts 绑定内核 | 按全局专家号过滤 F 权重，保留原生 Gate 参数，逐层核对 ExpertsSpec 与 Layout 一致，要求 BF16 且 alignment=1 |
| 服务 | torchrun、FFNService、管理端口、GPU 环境、接收线程、退出与资源释放 | gpu-stepmesh 适配器、扩展检查、启动拓扑与握手状态。只有 M2N 读取 network_plan 和 bucket_ladder |
| 调度 | 上游 DSA 各微批索引隔离、SM 预算和图填充修正 | 独立 Lane 和立即回包。首轮只跑单阶段 Eager，之后单独验证 Decode DBO2 和 XBO3/4，不切分 Prefill |

GLM 的 F 端不再走 vllm serve FFN Worker。F 端仍需 torchrun 创建四个进程的计算组，
供原生权重分配和内核初始化。每步专家数据只沿 A/F 定向通道收发，DeepEP 的 EP2
仅由 A 组成。F 不重复执行路由，也不乘路由权重。Router 已处理缩放，
代理 A 只按收到的 Top-8 权重加权一次。核对时同时比较专家输出和共享分支相加后的结果。

### 2A4F 启动和验收

先按[用户指南](STEPMESH_CONNECTOR_USER_GUIDE.md)准备扩展、四层 BF16 权重和 RDMA 地址。
[启动脚本](../../recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh)是单机联调样例，默认使用
A 卡 0、1 和 F 卡 2 至 5。不要把单专家的 16A256F 拓扑直接套入此六卡脚本。

```bash
export RDMA_IP=192.0.2.10 MODEL_PATH=/path/to/GLM-5.3-AFD-4L/bf16
export A_GPUS=0,1 F_GPUS=2,3,4,5
script=recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh
for role in scheduler0 scheduler1 attention ffn; do
  bash "$script" "$role" --dry-run
done
```

1. 预演不加载权重。实测前换成 A0 的 RDMA 地址，检查 `nvidia-smi`、端口和可用显存。
   确认 vLLM 加载本分支插件，A 端使用 DeepEP 1.2.1，A/F 均加载匹配 PyTorch ABI 的定向扩展。
2. 在四个终端使用相同环境，分别执行 `bash "$script" scheduler0`、
   `bash "$script" scheduler1`、`bash "$script" ffn` 和 `bash "$script" attention`。
   两个调度器监听 29181 和 29182，A0 托管 29180 控制面。F 的 torchrun 使用 29550。
   不要等 F 就绪才启动 A，两者要共同完成握手。脚本不接管其他进程。
3. 查询本机 29700 至 29703 的 `/status`、`/ready`。每个进程应显示
   `stepmesh_paired=true`、`compute_ep_world_size=4`、`experts_per_ffn=64`、
   `payload_format=bf16` 和实际 `experts_kernel`。核对四段专家号和对应的
   `attention_rank`。若握手阻塞，先查 scheduler、各端容量、层序、可见 GPU 和端口。
4. A 端监听本机 29401，模型名 glm4l。对同一四层原生 vLLM 基线输入相同 Token，
   比较 Top-8 ID、配对权重、逐 Token 相对 L2、logprobs 和贪心生成结果。
   覆盖单请求、空闲 F、热点 F、并发和多轮重复，记录版本与误差。
5. 请求完成后仅向 A 主进程发送 SIGTERM，核实 F 和 scheduler 按上文停机流程退出。
   正在执行的原生阻塞调用须另做超时测试。不要把控制面取消视作能中断所有 RDMA 操作。

### 第一阶段本地测试记录

Windows CPU，Python 3.12。服务、连接器、配置、模型映射、GLM 工具、Worker 与
DSA/微批补丁相关回归 497 通过，28 跳过（缺 vLLM 或未安装插件）。文档契约
另有 10 项通过。上游 #761 的 24 项多 Pod 脚本用例在该 Python 环境未找到 Bash，
未计入上述回归。用 Git Bash 单独预演了本项目的四个角色。

新增用例覆盖启动配置、错误的 F 世界大小和 Rank、单专家与多专家的状态上报、
未配对时拒绝就绪、取消控制面接收，以及不受支持的部署组合。CPU 使用模拟传输，
无法确认原生 CLI、真实 vLLM 模型构建、GPU 专家加载和推理。新增的原生 CLI 与权重
过滤测试在装有目标 vLLM 的环境中必须重新执行。M2N 的槽数要求仍为严格相等，
StepMesh 允许多预留槽位。

```bash
python -m pytest -rs tests/unit/ffn_faas \
  tests/unit/config/test_validation.py \
  tests/unit/connectors/gpu/stepmesh \
  tests/unit/model_executor/models/test_glm53_moe.py \
  tests/unit/model_executor/models/test_glm53_weights.py \
  tests/unit/model_executor/models/test_model_utils.py \
  tests/unit/package/test_package.py \
  tests/unit/model_executor/models/test_deepseek_v32_construction.py \
  tests/unit/model_executor/models/test_deepseek_v32_weight_policy.py \
  tests/unit/model_executor/models/test_deepseek_v2_construction.py \
  tests/unit/v1/worker/test_ffn_routed_experts_model_runner.py \
  tests/unit/compat/patches/test_gpu_deepseek_v32_dbo.py \
  tests/unit/compat/patches/test_gpu_mrv2_ubatching.py \
  tests/unit/v1/worker/test_model_runner_v2.py
python -m pytest -rs tests/unit/package/test_docs_contracts.py
```

### 0.32 回迁边界

暂不建立 release 分支。候选基线 `6757757` 已有独立 FFN 服务。保留两端相同的
协议、Layout、容量规划、Token 验证和单 F 多专家映射。移植时使用该分支的服务接口：

| 接口 | 0.34 | 0.32 候选基线 |
| --- | --- | --- |
| 连接器初始化 | experts_spec、各层 kernel 描述和对齐 | local_experts 字典，需从各层取专家号与权重布局 |
| 计算入口 | run_experts(payload, LayerExperts) | run_experts(payload, weights)，核实 Triton 与 w13 布局 |
| GLM | 原生 CUDA DSA 及 FFNExpertsSpec | 先核实 DSA 模型和算子，再决定回迁范围 |

不要在传输层按版本分叉。先回归单专家，再用 256 专家和 Top-8 验证回迁。
0.32 未实施，0.34 的 CPU 通过记录不代表其兼容性。

## 开发过程与验证边界

| 阶段 | 已实现 | 现有证据 | 接下来验证 |
| --- | --- | --- | --- |
| 定向通信 | StepMesh CUDA 扩展增加 `server_rank`，每个 A 独立连接一组 F | 早期六张 H20 跑通过定向 CUDA/RDMA 收发 | 部署时核对实际加载的扩展路径 |
| DeepEP 1.2.1 | A 端独立 EP 组，dispatch、分组、回传、combine | 早期 2A4F、每 F 一个合成专家、Top-2，A0/A1 最大绝对误差均为 0 | 新版先回归单专家帧 |
| Eager 与微批 | 各阶段独立 Buffer、请求、流和事件，F 收到后立即回传 | 早期 H20 上 Eager、DBO2、XBO3/4 共 6,300 行输入，七个检查点通过 | 多专家实机微批与性能 |
| GLM-5.3 | 前四层提取、BF16 转换、角色注册、权重过滤、单层参考计算 | Transformers 5.14.1 在 CPU 上加载四层，缺失、多余、形状不符均为 0 | vLLM 实际加载、专家内核与端到端结果 |
| 每 F 多专家 | 分组帧、连续专家范围、按 F 分配容量，兼容单专家 | 本地 CPU 模拟通信，覆盖全部专家、空闲 F、热点及多阶段逆序收回 | 多专家微批和双端服务 |

早期 H20 记录使用 PyTorch 2.11.0+cu130、DeepEP 1.2.1+73b6ea4 和 vLLM 0.26.0 的元数据及微批接口。正式服务代码按 vLLM 0.34.0 开发。每次记录都要写清启动入口和实际版本。详见 [H20 历史数据](STEPMESH_CONNECTOR_USER_GUIDE.md#observed-single-node-results)。

## 谁负责路由，谁持有权重

A、F 分别表示 Attention Worker 和独立 FFN 服务进程。TP1 下每个进程 用一张 GPU。F 端利用静态 EP 划分权重，逐层收到本地专家的输入后直接计算和回传。专家路由的 All-to-All 在 A 组内进行。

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
| A/F 模型选择 | [模型映射](../../afd_plugin/model_executor/models/model_utils.py)、[GLM 实现](../../afd_plugin/model_executor/models/deepseek_v32.py)、[配置校验](../../afd_plugin/validation.py) | A 保留 Dense、Router、共享专家。F 按全局区间选权重，原生模块还会加载 gate 参数 |
| 正式 F 服务 | [StepMeshFFNBackend](../../afd_plugin/ffn_faas/platforms/gpu/backend.py)、[RoutedExperts Runner](../../afd_plugin/v1/worker/ffn_routed_experts_model_runner.py) | 独立服务选择 FFN 专家模型，逐层校验实际 expert_ids 和分配范围 |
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

1. 在双端启动样例基础上补充自动结果采集脚本。验收时检查每个 F 的加载区间、层号和进程实际可见的设备。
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
