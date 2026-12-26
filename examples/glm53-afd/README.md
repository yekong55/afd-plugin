# GLM-5.3 的 A16 / F256 分离实验

本目录包含可在 CPU 上执行的协议测试、一个针对公开 StepMesh 的实验补丁和独立的 GPU 联调代码。尚未完成 Linux / CUDA 编译、RDMA 实机验证、GLM 权重加载或 vLLM 插件注册。不能用这些测试结果宣称已跑通 GLM-5.3。

## 拓扑

假设 A 端 DP16、TP1。16 个 A rank 共同加入唯一的 DeepEP EP16 组，256 个 F 不加入。按连续编号，每层全局专家 e 的代理和通道为 divmod(e, 16)，物理 F rank 为 e。top-k 在 A 端完成，权重随 DeepEP 的本次 dispatch 保存在 A 端。每个 F 按 layer_id 选择自己的专家参数。

    A0 ... A15   ── DeepEP dispatch（EP16，按专家展开）
                           │
                    A[a] 的 16 个槽
                   ╱      │        ╲
           F[16a]     F[16a+1] ... F[16a+15]
                   ╲      │        ╱
                   16 个原序回包
                           │
    A0 ... A15   ── DeepEP combine（EP16，回到 token 的源 rank）

例如 A2 上的 token 选中 E173 时，A2 通过 EP16 把这一行交给 A10。A10 用第 13 号槽单独发送给 F173。F173 只执行本层 E173。A10 将回包放回原槽并加权，EP16 再把结果归并到 A2。EP16 若跨两个 8 卡节点，A 内 all-to-all 可能也消耗 RDMA 带宽。

按 [GLM-5.3 主模型配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)，0–2 为 Dense，3–77 为 MoE。每层 256 个 routed experts，每 token 选 8 个，另有一个 shared expert。F173 常驻的是 75 组不同的 E173 权重。hidden=6144，moe_intermediate=2048，三张投影矩阵每卡约 75×3×6144×2048 = 2,831,155,200 个参数，约 5.27 GiB BF16 纯权重，不含运行时开销。示例把 dense 和 shared 留在 A，未覆盖 MTP、FP8、图回放或训练。

## 本地验证

在本目录执行 `python verify.py`，只需要 Python 3.10+ 标准库。单进程模拟 16 个来源、256 个独立目的地、每个专家一对固定容量缓冲区、变长消息与逆向归并。每行使用标量，按层和专家编号构造测试函数，与不经过通信的逐 token 计算相比较。它不调用 bridge.py、DeepEP 或 StepMesh。

- 主模型 75 个 MoE 层逐层独立测试。三条 lane 的回包可以交错，真实 collective 仍要求所有 A 按相同的 layer/stage 顺序调用。
- 覆盖热点专家、零行、空 DP rank、复用、缺包、乱序、重复、错误端点、过期、错误长度和容量溢出。GPU 实验尚未复现这些故障测试。
- 集群全局 T 个有效 token，逻辑上每层有 8T 个专家输入行和 8T 个输出行。无丢弃时均值为每 A 代理 T/2 行、每 F 有 T/32 行。热点上限可达 T 行每专家。首版可用 T 的上界配置容量。容量不足须全局中止或共同切批，不能单 rank 跳过一次 collective。
- bridge.py 的 BF16 双向激活总量为 8T×6144×4 字节，每层 192 KiB×T，另计头部、EP16 和控制通信。独立预留 C 行、L 个在途 stage，每个 A 的收发缓冲区共 16×2×L×(64+12288C) 字节。不同层采用相同地址前先等待对应回包和 GPU 消费完成。

## 定向 StepMesh 实验

[公开版本 1a66843](https://github.com/stepfun-ai/StepMesh/blob/1a668434ee7494138ac67e48981fb700e6548305/include/ps/af_tensor_app.h#L236-L314) 的 ZPush_ 对所有 server 广播，ZPull_ 按 server 分别提供地址。[get_batch](https://github.com/stepfun-ai/StepMesh/blob/1a668434ee7494138ac67e48981fb700e6548305/fserver/csrc/public.hpp#L65-L87) 还会等待本组全部 worker。本实验选用 16 个独立 StepMesh 会合域，每域 1 worker、16 server 和 1 scheduler。它们不改变唯一的 A 端 EP16 组。这是对公开库的一种拟议适配，原项目的实际 API 和分组实现仍未知。

在对应版本的 StepMesh 干净源码目录中，先把 PATCH 设成补丁文件的绝对路径。只在独立的测试环境中构建。

```bash
git rev-parse HEAD
git apply --check "$PATCH"
git apply "$PATCH"
make af
python -m pip install -e . --no-build-isolation
```

按 [StepMesh 说明](https://github.com/stepfun-ai/StepMesh/tree/1a668434ee7494138ac67e48981fb700e6548305) 准备 RDMA、CUDA、PyTorch 依赖并重建原生库。补丁增加 push_pull(..., sharded=True)，默认保留广播。新路径每个 server 只收 push_tensors[j]，每个 server 都对同一个 push 时间戳确认一次。pull 时间戳也由 16 个 server 各回复一次，避免对每一份分片等待 16 个回包。必须在一个 worker 上串行提交。空专家交换 64 字节控制头，不传激活，不调用专家。每次 send 对应一次全组 wait。此设计要求所有 F 在线。

[DeepEP EPBuffer](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/buffers/ep.py) 按当前 V2 系列接口编写，未与 afd-plugin 固定版本做依赖联合验证。bridge.py 用 BF16、do_expand=True、expert_alignment=1、do_cpu_sync=True，按有效行切分。各 stage 独立保留 EP handle、计数、权重和稳定地址。先发满容量的热身帧，F 用 register_recv_buffer 注册接收区。正式帧由 8 个 int64 头字段与原序 BF16 行组成。头字段依次为魔数、版本、序号、层、stage、专家、行数、宽度。序号在每个 stage 内严格递增，不能只用 decode step 编号。

## 两级设备验证（尚未执行）

smoke.py 由外部调度器启动，每个角色运行同一条 `python smoke.py`，进程间不共享对象。先运行一个 1A16F 星形组，确认不同 F 收到不同激活，再做全量。测试用固定公式替代实际专家，进程有限次运行。测试环境需隔离，给调度器配置整组超时与失败回收。原版 get_batch 和 barrier 可能无限等待，wait 超时可能直接终止进程。

| 环境变量 | 设置 |
|---|---|
| TEST_MODE | fabric 仅一组 1A16F，ep 为全部 16 组 |
| A_OWNER | 组内所有进程相同，fabric 用 0，ep 用本组 A rank 0..15 |
| DMLC_PS_ROOT_URI、DMLC_PS_ROOT_PORT | 每个 A_OWNER 独立会合地址，组内一致 |
| DMLC_NUM_WORKER、DMLC_NUM_SERVER、DMLC_GROUP_SIZE | 分别为 1、16、1 |
| DMLC_ROLE | 每域一个 scheduler、一个 worker、16 个 server |
| DMLC_NODE_RANK | worker 为 0，server 为本域槽号 0..15，scheduler 取 0 |
| DMLC_ENABLE_RDMA、DMLC_INTERFACE、DMLC_NODE_HOST | ibverbs、按节点指定通信接口和本机可达地址 |
| CUDA_VISIBLE_DEVICES、STEPMESH_GPU | 各计算进程只暴露一张分配好的卡，逻辑号 0，DMLC_RANK_OFFSET 和 DMLC_INSTANCE_ID 保持默认 |
| MASTER_ADDR、MASTER_PORT | 仅 ep 模式的 16 个 A worker 共用，独立于 StepMesh 会合地址 |

确认 StepMesh 物理 server 排序与槽号一致。先看满容量热身，再看动态行数是否正确。fabric 对每块响应做逐元素检查。ep 额外运行真实的 EPBuffer API，测试均匀路由、8 个热门专家、跨 rank 的置换路由。检查全部 worker 打印 verified 且所有进程退出。对 CP、TP、跨机网络、CUDA 版本、CPU 亲和性和运行库版本另做适配。设备实验包含显式 GPU 同步，不能用于性能估计。公开库的请求跟踪、响应元数据释放、时序重排和错误回收在长稳压测前需进一步审查。

## 真正接入 afd-plugin 尚需完成

1. 以 [7825a29](https://github.com/vllm-project/afd-plugin/tree/7825a29ce9411d223507da33194accb8df6a6057) 为基础。现有 GlmMoeDsaForCausalLM 有别名，但 [M2N 明确拒绝 GLM-DSA](https://github.com/vllm-project/afd-plugin/blob/7825a29ce9411d223507da33194accb8df6a6057/docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#L47)，且其 transport 要求全体 A+F 参与。建议新增独立 connector 和 A 端 MoE runner，F 使用独立服务入口，避免创建 272 rank 的联合 EP 组。补齐工厂、配置、模型校验、调度和退出逻辑。
2. 从原生 GLM router 提取真实 top-8 和归一化的无缩放权重，保留 sigmoid、选择偏置、noaux_tc 的原生语义。bridge.py 在 A 的接收行上应用一次权重，combine 后把 routed 输出乘 2.5，再加 shared。若原生 router 已经乘过 2.5，移除这里的第二次缩放。与原生模型逐层比较 BF16 舍入误差。
3. F 端替换 toy 为真实的 run(layer, expert_id, rows) 回调，只读本卡 75 层对应专家的 gate/up/down 权重，做 SiLU(gate(x)) × up(x) 再 down。先用 BF16 权重，标准 FP8 checkpoint 需要实现 scale 加载和原生量化语义。一卡每层只有一个专家，可直接使用单专家 GEMM。
4. 先对同一层的输出与原生 vLLM 做精度对照，再验证整模型 prefill/decode、logprobs、并发、退出与 XBO。所有 A 必须执行一致的 collective 序列，包括空的 DP rank。失败必须通知全组并中止，不能任由其余 rank 进入下一层。
