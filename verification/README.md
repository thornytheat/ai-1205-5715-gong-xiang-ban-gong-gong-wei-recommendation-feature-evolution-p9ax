# 排序特征向量交付与校验

本目录由纯标准库脚本生成，不依赖任何第三方包，可离线复跑。

## 交付物

| 文件 | 内容 |
| --- | --- |
| `ranking_feature_vectors.json` | 当前激活世代（`gen_v2_unified_desk`）下可直接进排序的稠密向量，逐行带 `feature_names`、`slot_mask`、`seq_mask` 与 `active_generation_hash`。 |
| `validation_report.json` | 同一次流水线运行的校验报告：跨代桥接、折外防穿越、密度归一、PSI 漂移、冷启兜底、批不变性、缓存对账。 |
| `build_delivery_report.py` | 上面两个文件的可复现生成器。 |
| `verify_business_invariants.py` | 针对业务不变式的端到端断言脚本。 |

## 复跑命令

```sh
PYTHONPATH=src python3 -I verification/build_delivery_report.py
PYTHONPATH=src python3 -I verification/verify_business_invariants.py
```

`-I` 隔离模式下脚本会自行把仓库 `src/` 加入 `sys.path`，不受外部环境变量影响。

## 不变式与系统裁定口径

1. **跨代切换/回滚语义锁定**：归一化统计、锚点索引、向量包全部以 `generation_hash = SHA256(code_version || canonical_json(generation))` 为缓存键；切版在 `BEGIN IMMEDIATE` 事务内联动把旧哈希缓存标记为 `stale`，回滚后产出的向量只可能对应当前激活世代字段含义。
2. **晚到旧批不复活旧统计**：缓存状态以世代哈希为准，旧代 `stale` 条目不会因新数据到达而重新变 `valid`；旧版原始记录必须先经 `bridge_record` 投影到当前代槽位才能进入向量，验证脚本 `[B]` 断言既有缓存状态不被回退、旧行数值槽位前缀保持世代锁定。
3. **成熟园区不用全局均值**：`warm_bookings >= 12` 的园区走 `WARM_PARK_DIRECT`，直接返回实测 `historical_ctr`；只有冷启园区在锚点桥接或 OOD 拒识后才可能使用全局先验，验证脚本 `[A]` 逐一断言。
4. **补值/零方差尺度裁定**：密度不再波动（方差 ≤ 1e-12 或 n < 2）时不做任何会改变排序尺度的缩放，统一输出有限 `z = 0.0` 并标记 `ZERO_VARIANCE_COLLAPSED`；缺失槽位走目标世代 `default_value` 并在 `missing_slots` 留痕，而不是静默缩窄可比范围。系统据此保证同一场排序内所有向量尺度一致、字段语义一致，审计对账 `obsolete_valid_entries == 0` 才允许参与排序。
5. **批不变性**：同一候选 `batch=1` 与混合长短 `batch=8` 的稠密向量最大绝对误差 `< 1e-6`（实测为 `0.0`），填充位由 `seq_mask` 锁零，不参与均值池化。
