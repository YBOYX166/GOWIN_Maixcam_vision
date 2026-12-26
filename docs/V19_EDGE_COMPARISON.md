# 限定已有模型的双目轮廓二次复核

## 结论

**工作站不启用这条路径。** 上一轮[独立边界首模](V19_BOUNDARY_STUDY.md)因全边界信号不足而全拒。这一次从通过原验收的刚体出发，分别考察亮度轮廓、亮度轮廓与地面联合解。开发集上保住了出数率，但两个版本都让三边与五项各损失 1 组，且没有新增合格组。

| 路线 | 早期组出数 / 三边（11 组） | 尺量出数 / 三边 / 五项（10 组） | 空场误报（6 组） |
|---|---:|---:|---:|
| 原 refine | 9 / 4 | 10 / 5 / 2 | 0 |
| edge_luma | 9 / 4 | 10 / 4 / 1 | 0 |
| edge_joint | 9 / 4 | 10 / 4 / 1 | 0 |

## 改了什么

- [边缘估计器](../verification/v19_verify/recover_edge.py) 对两眼可见边分别采集校正灰度剖面。每条线独立拟合照明和对比度，使用前后时间半窗和原生 Q6 约束刚体。联合版额外检查阴影缝和局部地面。两个版本都受原初模和原精化的位移范围限制。
- 8 组原拒测都保留，包括 6 组空场。两种变体各自接纳 5 个新解，3 次总体深度一致性退化、9 次分面深度退化、2 次观测不足维持原解。仅按观测与原始证据决定替换，预测函数无法读取尺寸、距离、目标类型或正确性。
- 9 项合成回归均通过，含纯斜坡、遮挡、极性反转、阴影与地面冲突。实测的计量结果优先。解算器只在验证目录，不参与实时决策。后续的观测应能直接区分箱体与地面接触、箱盖边缘与阴影，不能只用局部灰度拟合改善认定几何改善。

## 复现

先执行 [小型回归](../verification/v19_verify/recover_edge_test.py) 与[冻结预测](../verification/v19_verify/recover_edge_compare.py)。最后一行填前一步打印的文件名。仅使用授权开发数据，未读取盲测集，未改写现场数据和旧评分。

```powershell
python -s -B -X utf8 verification/v19_verify/recover_edge_test.py -v
python -s -B -X utf8 verification/v19_verify/recover_edge_compare.py
python -s -B -X utf8 verification/v19_verify/recover_edge_compare.py --grade recover_edge_predictions_时间戳.json --details
```

- 预测 SHA-256 为 `97470b889ec1f32e12badd1ff74b66abb1a56aa512e94b91f29a4ab38924f8db`。
- 评分 SHA-256 为 `e87056e3b76412d994f03a8f0090a5c0b63467381c7d052876f34cffdb32f4dd`。
- 开发回放中的计时与 PDS 编译重叠。此试验不评价实时帧率。
