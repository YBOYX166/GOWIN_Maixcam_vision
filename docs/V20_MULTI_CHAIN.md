# 720p 三视角联调，收包到网页实绘

[接收和测量](../software/host_pc/geometry_v11/v20/multi_chain/__init__.py) · [复现实验](../verification/v20_verify/multi_chain/check_chain.py) · [逐项复核](../verification/v20_verify/multi_chain/compare.py) · [本次统计](../verification/v20_verify/multi_chain/receipt.json) · [8+3 证据](V20_TRACKPROOF.md) · [求解](V20_TRANSLATION.md)

**结论**　同一批输入经过网包重组与异步建模，3 个单角提案和 3 个联合姿态均逐项复现文件直读解。2,500 帧都收齐、都画到画布上，平均 40.30 帧/秒。最少一秒绘制 32 帧，严格实时门槛未过。同一实物的证据不足，联合结果未进入显示。

## 输入及适用范围

2 米档 A 组开发合成，双目 1280×720 原始成像经过非恒等校正和 Verilator 原生输出。三次停稳各有 8 次原生双眼观测、紧接着 3 次独立 LIVE 复核，另有 11 次空场，共 44 个独立模板。每段后续重复 LIVE 图像以测持续收包和绘图，重复图不进入拟合，不以 2,500 次绘制宣称 2,500 次独立曝光。每一次停稳由回放端安排。本次没有观察转动过程。

发送侧模拟 94.4 MHz、3024×750 采样时钟。接收经 Windows 本机 UDP、IOCP、OHX1 历史恢复、几何线程、新鲜 Q6 检查、WebSocket、无界面 Edge 的 1280×720 Canvas。每个序号以画布实际绘制完成回执计数。发送侧和浏览器都在同一台电脑上，不含两块网卡、实物摄像头以及 HDMI 扫描。画布回执也不表示显示器已经发光。

## 两条独立的验收线

| 阶段 | 最少 1 秒 | 最少 5 秒 | 最少 10 秒 |
|---|---:|---:|---:|
| 合成源发出 | 33 | 188 | 389 |
| 工作站整帧 | 32 | 188 | 389 |
| 浏览器绘制 | 32 | 187 | 388 |
| 回执到站 | 32 | 187 | 388 |

4,547,526 包，三批历史完整，序号连续。整帧收到至绘图回执耗时中位 23.88 ms，P95 为 40.46 ms，最大 62.55 ms。源端本身也出现了低速窗口，无法由此推断 FPGA 算力上限。考核每个滑动窗口，禁止把缓冲重复帧当作新的实时画面。

| 停稳次序 | 首次取得可核对的几何解 | 首次绘出诊断 | 撤销结果 |
|---|---:|---:|---|
| 1 | 2.960 s | 2.975 s | 11 帧空场均无有效模型 |
| 2 | 3.334 s | 3.355 s | 11 帧空场均无有效模型 |
| 3 | 4.742 s | 没有放行 | 11 帧空场均无有效模型 |

时间从该次第一帧发出开始计。单角及三姿态的尺寸、角点、双眼投影、中心和体积均与独立封存的文件版相同。第三次有几何解，身份检查给出 `unobserved_scale`。本次允许在前两个姿态展示单角诊断，禁止把失效的旧框、第三次的候选或已离场的历史模型作为当前尺寸。

## 如何复查

先按 [原始光学渲染](../verification/v20_verify/material_set/README.md) 生成封存的开发套件，并完成 OHX1 发送库和工作站依赖构建。需 Windows、Node、Playwright、Edge 及相应本机编译工件。命令从仓库根目录执行，下面的 SHA 绑定本机此次输入。如果另行生成，替换为实际封存摘要。程序只绑定本机环回。

```powershell
$p = "verification/v20_verify/multi_chain"
python -B -X utf8 "$p/test_flow.py"
node "$p/test_clock.cjs"
$env:NODE_PATH = Join-Path $HOME '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'
python -B -X utf8 "$p/check_chain.py" material_mid 2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194 0 --capture-clock --minute
python -B -X utf8 verification/v20_verify/multi_chain/compare.py 20261227_233210_060457 c6125c9f5f549b429decb0931ab5fb6856e30658fa69a86916ee6fc66fcf5f14 material_reach2 7bd98b5c87c1d3582bef319184615fa87fb44445c2da82003b37f790301aa1f0
```

6 项流程测试与 700 次时基测试通过。长测会先封存统计，再按严格门槛给出进程返回码。本次长测返回失败，最后一条命令重新核对同一份报告和追踪文件的摘要及几何，不会重复跑网络或把速度失败改为通过。新一轮运行需使用新目录和对应摘要。
