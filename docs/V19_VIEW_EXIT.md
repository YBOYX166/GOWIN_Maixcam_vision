# V19 工作站帧率验证与浏览器退出

## 哪些结果可以用于验收

请从 [run_view.py](../verification/v19_verify/run_view.py) 启动正式测试。报告按本次工作站、浏览器和同一段时间的实测记录对账。最终帧率与有效点云以 [verify_chain.py](../verification/v19_verify/verify_chain.py) 的判定为准。单看采集完成、退出代码或窗口显示值都不足以判定通过。

一次 60 秒测试在启动后第 64 655 ms 已采完，第 64 708 ms 已关闭页面，第 72 714 ms 记录了 `browserblocked`。旧记录只有整个浏览器关闭动作超时的信息，无法判断是连接、进程退出还是清理阻塞。该次测试仍记失败，不能拿临时统计补成合格证据。

此次修改只拆分关窗检查，保持每个视图原定采样时长、同步锚点、任意连续 10 秒最低帧数算法、丢帧与异常判定。客户端总时限仍为 `50 + (单视图秒数 + 4) × 视图数` 秒。单视图 60 秒测试的上限仍为 114 秒。

## 如何判断卡在哪里

[present.cjs](../verification/v19_verify/present.cjs) 在所有视图采完后先写 `diagnostic_browser_*.json`，包含统计、帧序号、时钟和校验信息，标注 `qualified=false`，不记录图像。只有客户端和工作站正常结束并通过内容校验才发布 `browser_*.json`。新报告的 `shutdown.page_ms` 为关页耗时，其余 `*_ms` 均以关页结束为零点，彼此不累加。

| 阶段或失败码 | 定义与处置 |
|---|---|
| `page_close_timeout` | 页面未在 8 秒内关闭。检查页面与后台任务是否阻塞。 |
| `browser_close_timeout` | 浏览器关闭开始后 8 秒内没有正常断开调试连接。 |
| `edge_exit_timeout` | 调试连接已断开，仍未收到独立 Edge 主进程退出事件。 |
| `pipe_drain_timeout` | 主进程已退出，子进程管道尚未全部关闭。 |
| `browser_cleanup_timeout` | 主进程与管道均已结束，Playwright 关闭调用还没完成。 |
| `abnormal_edge_exit` | 提前退出、非零退出、收到信号或被终止。禁止发布。 |
| `client_descendants` | Node 已正常返回，但未能在剩余时限内确认匿名 Job 已自然清空，最多等 2 秒。禁止发布。 |
| `invalid_client_report` | 生命周期缺项、顺序异常、临时记录摘要不符、观测窗口不足或数据结构错误。 |

浏览器关闭总计最多 20 秒，包含前 8 秒断开检查。窗口已经采完才开始关页，这些等待不会把请求的 60 秒剪成较短片段。任何阶段失败时优先查本机 `.sim_out/v19/aborted_view_*.json` 的 `reason` 与 `client_steps`。不要把草稿更名、拼接不同场次或用强退后留存的统计充当实测。

## 进程边界

Windows 上由父进程先建立匿名 Job，再授权这次新建的 Node 启动独立无头 Edge。浏览器身份从 Node 本次启动的直接子进程事件获取，限定单个通过调试管道启动的 Edge，不扫描系统进程。正常关闭要求主进程自然返回 0、无信号、无终止标记，管道排空，Playwright 正常返回，Node 返回 0，且关闭 Job 句柄前剩余进程为零。发生异常时只回收本次自己的进程树。用户桌面的 Edge 不加入这个 Job。无需管理员权限，不复用登录会话，不保存截图。

## 离线回归

在仓库根目录执行，默认只跑合成用例。覆盖异常退出、各阶段超时、慢速自然退出、隔离失败、遗留子进程、窗口缩短、报告篡改以及工作站异常退出。

```powershell
python -s -B -X utf8 -u verification/v19_verify/test_view_exit.py -v
```

若本机 Node 已能加载 Playwright，且已安装 Edge，可单独运行无头本地画布检查。测试仅在临时目录中工作，使用 `about:blank` 与合成统计，不启动工作站、不接入相机或网卡、不生成正式报告。

```powershell
$env:PG200_EXIT_SMOKE = '1'
try {
    python -s -B -X utf8 -u verification/v19_verify/test_view_exit.py -v Shutdown.test_blank_edge
} finally {
    Remove-Item Env:PG200_EXIT_SMOKE
}
```

本机本轮 10 项合成测试通过。一次 12 秒无头画布检查中，关页耗时 26 ms，随后 36 ms 调试连接断开，535 ms 主进程正常退出，555 ms 管道关闭，651 ms 完成 Playwright 清理，Job 已清空。该检查只验证退出流程，实际板卡的帧率、精度与长期稳定性需要分别实测。
