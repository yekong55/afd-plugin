# 在 219 手动检查 DeepEP、StepMesh 和专家映射

以下命令适用于本次 GLM-5.3 四层 BF16、DeepEP 1.2.1 单机 EP2、2A4F 实验。
每张 A 代理 128 个全局专家，每张 F 计算 64 个专家。两张 A 的输入有重复，
判断来源时需要读 handle，不能仅按激活张量的数值匹配。

## 第一次离线调试

在 219 宿主机执行下列命令。离线模式只读已保存的 CPU 张量，不需要空闲 GPU。
只对可信的测试文件运行。不要在正在服务的多进程集合通信中单独暂停一个 rank。

```bash
cd /data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/packing-DhCV7o
docker exec -it -w "$PWD" -e CUDA_VISIBLE_DEVICES="" duqiqi_vllm_0.34 bash
python3 -m tests.gpu.stepmesh_debug_token after_2 --rank 0 --step 2 --stage 0 --row 0
python3 -m tests.gpu.stepmesh_debug_token after_2 --rank 0 --step 2 --stage 0 --row 0 --pdb
```

本地解压调试包后，进入包含 tests 和 after_2 的目录，在装有 PyTorch 的环境执行同样的
`python -m` 命令。附带的精简样本只包含 after_2 的 step 2。219 保留了每组完整数据。

每个 Top-8 分支会暂停一次。进入 pdb 后可运行以下命令。c 继续到下一条路由，q 退出。

```text
p (rank, row, k, expert, owner, slot, f, local, recv_row, f_row)
p source["experts"][row]
p source["weights"][row]
p frames[owner]["local_ids"][recv_row]
p frames[owner]["handle"][0]
p frames[owner]["handle"][3][recv_row]
p frames[owner]["handle"][4][:,owner]
p packet["counts"]
p packet["global_ids"][f_row]
p expert_map[expert]
p packet["weights"][f_row]
p packet["x"][f_row,:8]
p source["L3.mlp_in"][row,:8]
p output[:8]
p frames[owner]["partial"][recv_row,:8]
p source["combined"][row,:8]
c
```

## 跟踪一条真实路线

`after_2` 表示优化后的 DBO2。step 0 是整批 prefill，step 1–3 是 decode。
stage 和 row 均从 0 开始，row 指微批内的行。示例中 A0 的第 0 行输入为 100324，
位置为 8。Top-8 的第 0 项是全局专家 147，权重约 0.423067。

1. 源 A0 的 `experts[0,0]` 为 147。由 `divmod(147,128)` 得到 owner A1 和本地槽 19。
   同一个 token 命中同一 owner 的多个专家时，Dispatch 只需发送一行激活。
   不属于本 owner 的路由由 -1 标记，不能使用这些位置的 weight。
2. 在 A1 的单机 handle 中，`handle[0][:,1]` 给出按源 rank 划分的接收行累计末端。
   `handle[3]` 是对应源行号，`handle[4]` 是该进程作为源时的 token 到目的 rank 掩码。
   第 1、2 项是通道前缀表，第 5 项是 send_head。只读本地有效列。
3. A1 根据每个本地槽的行号、权重打包。全局专家 147 发给 F2，
   `divmod(147,64) == (2,19)`。包内专家 19 的起始行是它之前各槽的 counts 之和。
   本例 F2 第 0 行即该路由。空槽占一个计数位置但不占激活行。
4. F 端先从 expert_ends 恢复本地槽，转换为全局 ID 147，再由内核实际使用的
   `expert_map[147]` 找到本地权重槽 19。再看第 3 项专家 222，A1 的槽为 94，
   F3 的槽却是 30。两个本地编号不能混用。
5. 本轮 F 在 GEMM2 使用权重，回包 y 已加权。owner 在 FP32 中按接收行累加，
   转 BF16 得到 partial。DeepEP Combine 用同一个 handle 还原源 rank 和行号。
   工具独立校验实际发收帧、partial 和合并结果，再打印前八个 BF16 值。

## 文件与断点

- `before_1` 至 `before_4` 和 `after_1` 至 `after_4` 对应两版和四种调度。
  上轮 `precision-E7GeuO` 没有保存扩展字段，只能用普通审计器检查。
- `a{rank}-{step}.pt` 包含 stages 与完整 logits。A 的 `seq` 决定匹配的
  `f{F编号}-{stage}-{seq}.pt`。seq 含预热偏移，不能用 step 代替。
- `attention.log`、`ffn.log`、`scheduler0.log`、`scheduler1.log` 为进程日志。
  `done` 与 `perfdone` 为客户端结果，`time0.json` 和 `time1.json` 为计时事件，
  `report.json` 是逐微批审计。客户端成功时它的日志可以为空。
- 在源码中从 `afd_plugin/connectors/gpu/stepmesh/deepep_comm.py` 的 dispatch 和
  Dispatch.combine 开始，沿 transport.py 的 Lane.submit、protocol.py 的 Slot.pack_request、
  connector.py 的 run_experts 跟踪。F 端看 `afd_plugin/model_executor/ffn/gpu/wires/deep_v2.py`
  的 _global_ids 及 `routed_experts.py` 的 FFNRoutedExperts._run。
  文件名 deep_v2 是 vLLM 的行格式适配层，本次 A 端通信库实际为 DeepEP 1.2.1。
- 新采集仅由测试插件 stepmesh_serve_fixed 启用。离线脚本限定为单次 Combine 的
  attention 或 ffn；高精度四次 Combine 使用 stepmesh_serve_audit 进行重算。

## 手动重跑

在宿主机本次目录执行。suite.sh 会切换当前实验目录的 protocol.py，禁止与同目录的
其他试验并行。先用 nvidia-smi 查看占用，另建独立目录保留现有结果。
每组启动 2 个调度器、2A 和 4F，并使用 219 上的映射锁页内存、既有依赖与四层模型。
脚本在检测到其他计算进程时中止。原始实验目录中的 nr 指向此前同机采集的原生基线。

```bash
cd /data3/duqiqi/afd_plugin_with_stepmesh/afd-plugin/packing-DhCV7o
nvidia-smi
new=$(mktemp -d "$PWD/../manual-XXXXXX")
tar --exclude=__pycache__ -cf - afd_plugin tests *.py *.sh *.dist-info nr | tar -C "$new" -xf -
cd "$new"
bash suite.sh before_2 after_2
docker exec -w "$PWD" -e CUDA_VISIBLE_DEVICES="" duqiqi_vllm_0.34 python3 compare_pack.py 2
```
