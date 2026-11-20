# DMFF / DynaMol 实验控制

本次修改不启动正式训练，不修改已有运行目录内的代码快照、权重、划分或结果。
正在独立运行的 KIBA DMFF fold 4 继续使用原快照；KIBA 自动调度保持取消。

## 已实现

- 两模型共用 `protocol.py` 的 float64 MSE、含并列值的 CI、原 DeepDTA rₘ² 公式。
  无可比较标签时 CI 为 null，标签或预测恒定时 rₘ² 为 null，不伪造零分。
- 相同 cuDNN 确定性设置及独立的 DataLoader 随机生成器；训练种子均为 base seed + fold。
  这不保证所有 CUDA/PyG 算子逐比特确定，也不保证不同结构消耗相同的随机数。
- DynaMol 默认仍为 100 轮端到端、0 轮预热；学习率现为初始 0.001、最低 0.00001 的分阶段余弦退火，与当前 DMFF 使用相同规则。阶段长度仍有差异，实际学习率序列尚未对齐。batch size 为 128，
  梯度裁剪改为关闭。上述变化应标明为新协议，旧成绩不能视为新协议重跑结果。
- DynaMol 可配置 constant/cosine 调度、eta_min、梯度裁剪、可选预热，单卡和多卡均传递参数。
- DMFF 基线可配置对应的 `DMFF_LR`、`DMFF_SCHEDULER`、`DMFF_LR_ETA_MIN`、
  `DMFF_GRAD_CLIP`、`DMFF_BATCH_SIZE`、`DMFF_DETERMINISTIC`，默认保持原 100+200 轮及分阶段余弦调度。
- 新运行保存实际协议、学习率历史（DynaMol）和每折 pair 重叠检查；旧结果目录禁止混写（DynaMol）。

## 训练参数映射

| 控制项 | DynaMol CLI | DMFF 环境变量 |
|---|---|---|
| 主训练轮数 | `--epochs`，默认 100 | `DMFF_NUM_EPOCHS`，默认 200 |
| 预热轮数 | `--warmup-epochs`，默认 0 | `DMFF_WARMUP_EPOCHS`，默认 100 |
| batch size | `--batch-size`，默认 128 | `DMFF_BATCH_SIZE`，默认 128 |
| 学习率 | `--lr`，默认 0.001 | `DMFF_LR`，默认 0.001 |
| 调度 | `--scheduler constant/cosine`，默认 cosine | `DMFF_SCHEDULER`，默认 cosine |
| 余弦下限 | `--eta-min`，默认 0.00001 | `DMFF_LR_ETA_MIN` |
| 梯度范数裁剪 | `--grad-clip`，默认 0 表示关闭 | `DMFF_GRAD_CLIP`，默认 0 |
| 确定性 | `--deterministic/--no-deterministic` | `DMFF_DETERMINISTIC=1/0` |
| 允许旧 pair 重叠 | `--allow-pair-overlap` | `DMFF_ALLOW_PAIR_OVERLAP=1` |
| 训练种子 | `--seed` | `DMFF_SEED` |
| 共用划分目录 | `--split-dir` | `DMFF_SPLIT_DIR` |

`--epochs` 始终表示主训练轮数，总轮数为 warmup_epochs + epochs。
可选预热不是原 DMFF 预热的等价实现，也尚未验证能提升性能。

## 可选两阶段设计

`--warmup-epochs 100 --epochs 200 --warmup-mode full_online --scheduler cosine`：

1. 预热时全部有效残基门控为 1，不使用口袋监督；其余模块按亲和力 MSE 训练，ESM 缓存保持冻结。
2. 加载仅按预热验证集 MSE 选择的权重；正式阶段恢复模型配置中的门控模式，重建 Adam 与调度器。
3. 每阶段独立调度，正式训练结束后只测试正式阶段验证最优检查点；不在预热阶段查看测试成绩。

`--warmup-mode same` 保持两个阶段的模型模式不变，用作阶段切换对照。
这些是可选机制；尚未决定最终使用 300 轮直接训练还是 100+200 两阶段。
参数均可在保存的 `training_protocol.json` 和 checkpoint 中追溯。

## pair 分组划分

新增 `splits/davis_pair_grouped_seed0/` 与 `splits/kiba_pair_grouped_seed0/`。
原 CSV 和旧划分不变。新划分按精确 SMILES + target_key 分组，保留组内全部重复行，
训练/验证/测试比例在组层面约 70/10/20，行数可能略有变化。每个 pair 只属于一个集合。
不等价于 cold-drug、cold-target，也未将不同 SMILES 写法或不同 target 别名归一。

两模型必须指向同一个划分目录。生成命令（需使用新的空目录）：

```bash
DynaMol-DTA/.venv/bin/python comparison/prepare_splits.py \
  --csv DMFF-DTA-main1/kiba_processed_300_add_range.csv \
  --output comparison/splits/kiba_new --folds 5 --seed 0
```

Davis 旧划分无重复 pair，可继续用于与已有成绩对应的实验；新分组划分的索引不同，
不能把新划分上的 DynaMol 与旧划分上的 DMFF 成绩放在同一对比中。
新训练默认拒绝跨集合重复 pair；仅复现历史协议时显式允许重叠。

## 输入核查与剩余限制

实际数据审计见 `../reports/davis_input_audit_20261105.json` 和 `../reports/kiba_input_audit_20261105.json`。
Davis 30,056 行，无重复 pair；KIBA 118,083 行，591 条重复 pair 行（218 条完整行重复）。
两库蛋白窗口最大 958；SMILES 内容 token 最大分别为 79 和 532，均未触及基线 540/1000 截断上限。
CSV、SMILES 词表一致；此前已逐文件核实 Davis 接触图副本相同。
KIBA ESM 缓存有序列元数据可核对；Davis 的旧缓存无序列元数据，需要重新提取或取得可验证的来源，
目前只能检查形状，不能据此声称序列身份已验证。

原始 DMFF 的 SOS/长度掩码、基于 token 的原子特征，与 DynaMol 的显式掩码、RDKit 原子顺序、
ESM 和在线特征更新仍有区别。本次未把原始基线改造成另一种架构；完整模块归因仍需统一骨干消融。
每折至少重复多个训练种子（例如 base seed 0/100/200），相同配对种子用于两模型。
相同轮数不等于相同计算量，正式运行仍需记录耗时、显存、参数量和相同的调参预算。

## 验证

```bash
DynaMol-DTA/.venv/bin/python -B -m unittest comparison.test_protocol -v
cd DynaMol-DTA
.venv/bin/python -B -m unittest tests.test_integration tests.test_multigpu -v
```

测试使用自动删除的临时目录，覆盖指标独立参考计算、分组隔离、两模型划分读取、
阶段切换、门控全开、检查点重放和多卡参数传递，不产生正式实验成绩。
