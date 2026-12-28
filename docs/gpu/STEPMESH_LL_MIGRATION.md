# StepMesh 与 DeepEP Low Latency 迁移方案

设计记录，尚未接入。基线为 afd-plugin `65f4b92` 和 StepMesh `619a7ef`。
当前插件运行的是 DeepEP 1.2.1 Normal 路径。GraphProxy 的多 Stage 测试属于独立传输验证。
见[既有功能与回归范围](STEPMESH_GLM53_DEVELOPMENT.md)。

## 目标与边界

通过官方 vLLM 与 afd-plugin 部署，保留现有独立 FFN Service、模型注册、权重加载、
原生专家算子和微批调度。所有改动限于插件或 StepMesh。新增功能显式启用，
默认配置继续用 Normal。初期覆盖 CUDA BF16 Decode，保留 Normal 作为对照和回退路径。
以下接口名及配置均为提案，不是当前可用参数。

```mermaid
flowchart TD
    R[原生 Router 与 TopK] --> S[插件 Remote Experts]
    S --> D[LL Dispatch]
    D --> P[按有效行拷贝或紧凑打包]
    P --> A[GraphProxy 批量发送]
    A --> F[独立 FFN Service]
    A --> X[共享专家与 DBO yield]
    F --> W[按 Stage 等待回传]
    X --> W
    W --> L[恢复 LL 专家行布局]
    L --> C[LL Combine 使用原路由权重]
    C --> O[模型原生合入共享专家]
```

## 模块落点

路径相对 afd_plugin。新增代码优先放在 connectors/gpu/stepmesh/，模型不依赖传输实现。

| 模块 | 复用或新增 | 约束 |
| --- | --- | --- |
| model_executor/ffn/remote.py | 复用传入 TopK、共享专家与 yield 顺序 | 输出写入独立 ref_tensor，保留 TP padding 掩码，检查路由缩放和共享专家各执行一次 |
| v1/worker/attention_model_runner_v2.py、forward_context.py、v1/worker/dbo.py | 复用官方微批、捕获、重放和 DP 协调 | Stage ID、真实行数和 padding 不能混用，不复制引擎调度器 |
| layout.py、control.py | 增加显式 EP 组大小、专家到 F 映射、协议版本和容量协商 | 区分 DP rank、EP 组和组内 rank、F 端全局编号、组内 peer、专家槽 |
| deepep_comm.py | 原样保留 Normal，对照验证 | 不改变已上线测试路径的精度选项 |
| 新增 deepep_ll.py | 封装组初始化、LL Dispatch、hook、Combine、销毁 | 仅依赖经过验证的 DeepEP 接口，避免版本相关类扩散 |
| 新增 expert_copy.py | 按 GPU counts 拷贝有效行，按需生成专家偏移和逆映射 | 固定地址及容量，禁止 .item()、.tolist() 和依赖动态输出长度的分配 |
| connector.py、execution.py、graphs.py | 选择后端，管理每 Stage 生命周期及图外回退 | 仅已验证的 LL 配置解除分段边界，Normal 保留分段捕获 |
| transport.py、protocol.py | 版本化请求、应答，接入 StepMesh GraphProxy | 既有带头帧与四维裸矩阵不能直接互换 |
| ffn_faas/service.py、v1/worker/routed_schedule.py | 复用独立服务及专家计算 | 核对逐层逐 Stage 的接收与空批推进，先不重构 F 算子 |
| StepMesh | 复用共享 Proxy、非阻塞完成检查及 RDMA | 保持与模型无关，仅当协议需要时增加通用元数据及多来源能力 |

## 数据与协议

设 E 为路由专家总数，G 为当前 EP 组大小，M 为每源 rank 的最大 Token 数，H 为隐藏维度，
S 为 Stage 数。均匀分配时每 A 代理 L=E/G 个专家，单专家保守容量 C=M×G。

- Dispatch 输入为激活、TopK ID，A 保存当前批次的权重。BF16 输出视为 [L,C,H]，
  counts 为长度 L 的 GPU 整数向量。只读前 counts[e] 行，保留返回 Handle，执行接收 hook。
- 每 F 一个专家时使用 [S,L,C,H] 固定收发区。只有在 peer 与专家槽一一同序时，
  才能直接把 recv[stage] 作为 Combine 输入。非恒等映射按逆映射还原。
- 每 F 多个专家时，先按 peer 聚集，再按该 F 的专家顺序紧凑打包，携带各专家行数。
  每个 peer 有效行数是所属专家行数之和。按同一偏移将结果散回 [L,C,H]。
  例如 2A4F、256 个专家，每 A 的 128 个 counts 不能直接作为两个 peer 的 counts。
  设每 F 有 K 个专家，保守行容量为 K×C，另需校验实际内存上限和单条消息字节限制。
- F 仅计算未加权的路由专家输出，保持行顺序。LL Combine 使用同批 TopK ID、原始 FP32
  权重和 Handle。禁止叠加既有 F 加权或 Normal 本地 index_add。初版使用 zero_copy=False。
  模型级共享专家相加、路由缩放和 TP 归约按原模型约定核对。
- 收发显存预算按每个方向的实际行宽分别计算。每 Stage 的 BF16 连续双向矩阵共约
  4×L×C×H 字节，另计元数据、图池、DeepEP 内部空间及多专家工作区。超过容量或
  接口字节上限时，不得截断有效行。

### 接入前必须解决的问题

1. **空批与层号**。GraphProxy 对零行不发包，现有服务按固定顺序等待并推断层号。
   首选验证每个活跃 Stage、每层、每个 peer 都有一个固定控制头，零行也发头并确认，
   F 跳过 GEMM。携带会话、序号、层、Stage、合法行数和专家边界。同一进程重启应拒绝旧回复。
   可选设计是独立控制通道明确跳过集合。任何设计都需 A/F 协商一致。
2. **可变长度**。现有 send_batch 的 counts 单位是行，收发共享同一行数。
   首个协议原型可用等长字节帧，固定头加有效 BF16 数据，两向保留等大头区，
   显式检查整型范围、对齐和消息上限。这样单专家数据区也可能有头部和步长，
   不能无条件声称整块接收区可直接 Combine。先通过布局测试，再考虑分离元数据。
3. **并发与顺序**。每 Stage 独占收发区及上下文，最多一批在途。独立测试允许乱序，
   现有 F 调度按层、Stage 取请求。先要求发送与接收顺序匹配；否则需按标签分流。
   多 A 共享 F 需来源隔离，现有单 worker 约束下应在启动期拒绝。
4. **图重放生命周期**。状态按空闲、已分发、已发送、回包完成、Combine 完成、可复用推进。
   Python 只负责建图期绑定，重放期的序号、counts、数据和动态层信息须由 GPU 或代理推进。
   不能依赖每次 replay 执行 Python 字典更新。验证 LL 内部双缓冲、Handle、hook 和事件的
   真实存活时间，确认 Copy 完成后复用输入，Combine 完成后复用输出。XBO3/4 必须用
   延迟回包实测；若有覆盖，限制同时在途数或隔离通信资源，未通过前保留分段路径。
5. **集体通信一致性**。先做启动时显式选路。混合 Prefill/Decode、DP 空闲、超容量及
   不可捕获形状必须在 Dispatch 之前全组决定路径，再通知 F。发包之后禁止单 rank 回退重发。
   现有网络超时和 GPU trap 是进程级失败，要在故障测试中检查退出与重启。

## 分阶段交付与验收

| 阶段 | 最小交付 | 通过条件 |
| --- | --- | --- |
| 0 | 配置、专家映射、容量和协议单测 | 1、2、64 专家每 F；空批、非法映射、错层、旧序号、溢出均有正反例 |
| 1 | 纯 DeepEP LL，不接 StepMesh | EP2 先用恒等和按专家编号变换验证原 Token、TopK 权重与顺序，再验证 EP8。含同一 Token 命中多个本地专家和空 rank |
| 2 | LL 加独立 StepMesh，单个专家每 F | 小专家数 2A4F 通信样例，短包、满包、空包、收发字节与有效行逐项一致；区分控制头和数据 |
| 3 | 多专家协议和独立服务 | 2A4F、256 专家、Top8、每 F 64 专家，逐专家核对输入、未加权输出、Combine；停机后同端口恢复 |
| 4 | 插件 Eager 接入，再依次开启 DBO2、XBO3、XBO4 和图内执行 | 固定输入与解码前缀，按相同微批布局比较 TopK、逐层张量、完整 logits；覆盖延迟回包、连续批处理、DP 不均衡、超容量回退和恢复 |
| 5 | 版本与规模 | 独立验证 0.32 后端、跨节点 EP 及多来源 F。单机结果不替代多机结果，功能通过后再评估性能 |

数值对照分三层。通信复制和顺序还原要求有效区域逐元素一致，尾部哨兵保持不变。
加权和与 FP32 参考对照，报告最大、平均绝对误差和非有限数。四层模型对比
原生整批、原生微批、Normal 微批和 LL 微批，记录路由差异、Top1 和完整 logits。
按相同基线重复运行确定 BF16 容差，不能直接把旧图路径的零误差当成 LL 验收结果。
复用 [Token 调试](STEPMESH_TOKEN_DEBUG.md) 和 [固定输入验证](../../tests/gpu/stepmesh_serve_fixed.py)。

## 版本管理

主开发基于 vLLM 0.34。0.32 候选基线为 afd-plugin `6757757`，即升级提交
`bfeac07` 的父提交，已包含独立 FFN 服务、Remote Experts 及 V2 Runner。
先核对模型注册、GLM 权重映射、DP 进程组、微批回调和图捕获接口；
按依赖顺序移植通用代码、Connector、服务适配、模型和测试。版本差异收在兼容层。
仅在确认插件扩展点不足时增加小范围补丁，并对未启用 StepMesh 的模型做回归。
不修改安装目录下的 vLLM 源文件，不将生产模型代码直接复制到插件。
