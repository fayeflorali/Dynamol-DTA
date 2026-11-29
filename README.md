# DynaMol-DTA

Dynamic Pocket-guided Multiscale Molecular Learning for Drug–Target Affinity Prediction

以 DMFF-DP1 的动态口袋与在线联合图机制为骨架，合并 ESM-2 逐残基表示和 MolUNet 多尺度原子编码。
工程独立运行，不会在运行时导入三个同学项目中的文件。来源见 [PROVENANCE.md](PROVENANCE.md)。

## 当前模型

```text
蛋白质窗口 → 冻结 ESM-2 缓存 [L,640] → 可训练投影 → 双向 LSTM [L,256]
                                             ├→ masked mean → MolUNet query
药物 SMILES → RDKit 原子/键图 → MolUNet → 多尺度原子表示 [A,256]
                                             ↓
                          ESM 残基 + MolUNet 原子 → DP1 动态口袋门控
                                             ↓
                     门控残基 + 药物原子 + 全局节点 → 联合图 GIN
                                             ↓
SMILES BiLSTM + 蛋白 BiLSTM → 三路序列注意力 → 残差前馈层
                                             ↓
                           768→2048→512 融合 → 与图表示融合 → 亲和力
```

- ESM-2 离线提取；投影层、两层蛋白双向 LSTM（每方向128维）、MolUNet、选择器、GIN和预测头参与训练。蛋白 LSTM 按真实序列长度处理，padding 不参与序列编码。
- 药物图仅有 RDKit 原子和化学键；联合图有残基、原子、全局节点。两套边索引分别管理。
- MolUNet 解池化输出与 RDKit 原子顺序一致，避免通过 SMILES token 推测图节点编号。
- 三路序列注意力输出经 `768→1024→768` 残差前馈层，再经 `768→2048→512` 融合层，与 DMFF 的序列融合规模一致。
- 口袋默认采用 DP1 的 straight-through 二值门控和 0.5 残差信号下限，并不删除节点/边。
- `pocket_ratio=0.15` 是软分数初始化先验，不是严格选择 15% 残基的 top-k。
- 当前口袋在 CSV 已给定的蛋白质窗口内建模，不是全长蛋白质口袋搜索。

默认配置启用 `protein_sequence_encoder=true` 和 `dmff_sequence_fusion=true`。两项可以独立设为 `false`，用于比较各自贡献。历史模型按 checkpoint 内保存的配置恢复；缺少这两个配置项时沿用原结构。

## 环境

```sh
pip install -r requirements.txt
```

本工作区的独立环境位于 `.venv/`，可用 `source .venv/bin/activate` 激活，或直接用 `.venv/bin/python train.py ...`。该环境包含 CUDA 12.8 版 PyTorch；运行 GPU 训练前仍须确认 `nvidia-smi` 正常且 `torch.cuda.is_available()` 返回 `True`。如需管理依赖，可使用 `uv pip install --python .venv/bin/python -r requirements.txt`。

CUDA 版 PyTorch/PyG 应按对应 CUDA 版本安装。在线提取 ESM-2 另需 `pip install fair-esm`；
已有缓存时，训练过程不需要加载 fair-esm 或下载 ESM 模型。

当前工作区已使用 `/data/chenjunbai/dmff/dmff/bin/python` 完成 CPU 验证。

## 先验证代码

从本目录执行：

```sh
python -m unittest tests.test_integration tests.test_multigpu tests.test_protein_fusion tests.test_early_stopping -v
```

集成测试使用临时合成数据验证前向、反向、训练和 checkpoint 恢复；合成特征的分数不能用于汇报模型效果。
当前容器不允许多进程 DataLoader 所需的 socket，因此多 worker 检查会跳过；训练请使用 `--workers 0`。

支持 `--early-stopping-patience 30`：每个阶段验证 MSE 连续30轮未降低时结束该阶段，恢复该阶段验证集最佳模型。默认值0关闭早停。`--epochs` 指定主训练上限，测试成绩使用验证集选出的最佳模型计算。

默认每折执行 100 轮端到端训练，单卡、多卡和直接调用训练函数采用相同默认值；可通过 `--epochs` 覆盖。最佳检查点按验证集 MSE 选择。支持可选预热，默认预热为 0 轮。历史实验使用各自保存的代码快照与轮数；KIBA 自动调度已取消。

学习率默认与当前 DMFF 采用相同规则：Adam，初始学习率 0.001，余弦退火最低学习率 0.00001，每个阶段的 `T_max` 等于该阶段轮数，每轮训练后更新。单卡、多卡及直接调用训练函数均默认 `cosine`。这不代表训练预算已对齐：DMFF 默认预热 100 轮加主训练 200 轮，DynaMol 仍默认无预热、主训练 100 轮；阶段长度不同，实际学习率序列也不同。

实验控制、可选预热和共享分组划分见 [比较协议](../comparison/README.md)。新增默认设置：batch size 128、梯度裁剪关闭、cuDNN deterministic 开启；默认轮数仍为 100，预热为 0。

## 准备真实数据

CSV 必需列：

```text
compound_iso_smiles,target_key,target_sequence,affinity,
target_sequence_start,target_sequence_end
```

Davis 还使用 `uniprot` 列作为缓存文件名；没有该列时使用 `target_key`（例如 KIBA）。
窗口采用零起点、左闭右开 `[start,end)`，必须满足 `end-start == len(target_sequence)`。
affinity 按 CSV 的现有标度读入，代码不额外转换为 pKd。

- `esm-dir/<uniprot>.pt`：窗口对应的 `[L,640]` float tensor，兼容同学版本的缓存；
  新提取器额外保存原序列与模型名称，可检测同长度但不同序列的错配。
- `contact-dir/<uniprot>.npy`：完整蛋白质方形接触图，程序按窗口切片，默认阈值 `>0.8`。
- 同一个缓存 ID 不能对应两个不同窗口，遇到冲突直接报错。
- 不截断 SMILES 或蛋白质窗口；batch 内动态 padding。超长窗口需调小 batch size。
- 当前 MolUNet 路径要求每个药物至少包含一个化学键，无键分子会明确报错。
- 不自动复制大数据、下载模型或静默跳过不合格样本。

可用新提取器生成带序列校验信息的缓存：

```sh
python extract_esm2_features.py --dataset davis --csv /path/davis_processed.csv --out-dir /path/esm2_embedding_davis --device cuda:0
```

如缓存已存在，默认跳过；需要按当前 CSV 重新提取时加 `--overwrite`。

## 训练与独立评估

将示例路径替换为实际路径。相对 CLI 路径按当前工作目录解析，默认词表/配置按脚本目录解析。

```sh
python train.py --csv /path/davis_processed.csv --esm-dir /path/esm2_embedding_davis --contact-dir /path/target_contact_map_davis --device cuda:0 --epochs 100 --batch-size 128
```

默认五折；加 `--fold 0` 只运行第一折。`--workers 2` 可启用数据加载子进程。

### 四张 GPU 并行跑五折

在本目录执行（每折 batch size 为 128，每折训练 100 轮）：

```sh
.venv/bin/python -u train_multigpu.py \
  --csv davis_processed_300_add_range.csv \
  --esm-dir esm2_embedding_davis \
  --contact-dir /data/chenjunbai/dmff/DMFF-DP1/target_contact_map_davis \
  --gpus 0,1,2,3 \
  --folds 5 --epochs 100 --batch-size 128 --workers 0 \
  --output runs/davis_5fold_bs128_4gpu
```

调度器先在四张卡上分别运行 fold 0–3，某张卡完成后自动运行 fold 4。
每折为独立进程和独立模型，沿用固定数据划分与 `seed + fold` 随机种子；
`batch-size` 是单折、单卡的批次大小，不需要乘以卡数。
`--gpus` 指定当前进程可见的 CUDA 编号，遵循 `CUDA_VISIBLE_DEVICES`；
多卡入口由 `--gpus` 决定设备，不使用继承的 `--device`，也不接受 `--fold`。

输出目录必须为空或尚不存在，防止混入旧结果。每折输出位于
`<output>/foldN/`：`train.log` 为完整日志，`foldN.pt` 为验证集选择的最佳模型，
`foldN.json` 含测试指标与训练历史。全部成功后，顶层 `metrics.json`
汇总五折结果和 `mean_mse`。任意一折失败时调度器报错并停止其他子进程，
保留已有日志和模型；Ctrl+C 也会清理训练子进程。

日志和训练历史中的 `train_seconds` 记录训练耗时，`epoch_seconds`
记录训练加验证耗时，不含保存 checkpoint 的时间。
可先用 `--epochs 1` 和新的输出目录验证完整五折流程。

初次调试可用 CPU、小批次和一轮训练；实际数据仍需完整且各划分非空。
`--output` 可指定运行目录，默认创建带时间戳的新目录。

数据划分直接复用 DP1 的固定 pair 划分算法：默认五折对应约 70%/10%/20%。
划分固定 seed=0，`--seed` 只影响训练随机性。
可以通过 `--split-dir` 指向已有 DP1 划分目录，但 CSV 内容、文件 stem、行数和折数必须匹配。
PNA 度分布仅从训练折药物图计算。每折从新模型开始，不跨折传递权重。

```sh
python evaluate.py --checkpoint /path/run/fold0.pt --csv /path/davis_processed.csv --esm-dir /path/esm2_embedding_davis --contact-dir /path/target_contact_map_davis --device cuda:0
```

checkpoint 包含 config、PNA 度分布、词表尺寸、模型参数、样本划分和数据文件指纹。
独立评估核对 CSV、词表、ESM 缓存、接触图及口袋标签后，只评估保存的测试索引。
早期模型 checkpoint 不直接兼容；当前默认仅 ESM-2 使用外部预训练表示，其余融合模块从头训练。

## 动态口袋与监督配置

编辑 `config.json`：

| 配置 | 含义 |
|---|---|
| `pocket_mode=dynamic_pocket` | 药物条件残基门控 |
| `pocket_mode=static_sparse` | 不使用当前药物条件的残基门控 |
| `pocket_mode=full_online` | 残基全部通过，联合图仍在线构建 |
| `pocket_loss_weight=0` | 默认只训练亲和力损失 |

可通过 `--pocket-labels pocket_labels_davis.npz` 加载 DP1 的窗口标签，文件以 target_key 为键，
值为与窗口等长的二值向量。将 `pocket_loss_weight` 设为正值启用辅助监督。
缺少注释的样本不参与口袋损失；DP1 原有“辅助监督不更新外部编码器”的梯度隔离逻辑被保留。
独立评估时须提供训练时使用的同一标签文件。

当前已提供三种口袋模式；尚未实现关闭 ESM-2/MolUNet 的完整消融基线。
比较三个旧项目与新模型时，还需要统一数据窗口、固定划分、训练预算和预训练来源。

## 代码导航

- `dynamol/model.py`：完整融合前向计算。
- `dynamol/data.py`：RDKit 构图、窗口/特征校验、双图 batch。
- `dynamol/dynamic_pocket.py`：DP1 选择器。
- `dynamol/molunet/`：MolUNet 编码器及依赖。
- `dynamol/dmff_layers.py`：DP1 的联合图 GIN 和注意力。
- `dynamol/engine.py`：训练、指标、保存/恢复。
- `train.py`、`evaluate.py`：有主入口保护的命令行入口。

Davis 完整五折训练已完成，结果位于 `runs/davis_5fold_bs128_4gpu_20261104_005314/`。DMFF 与 DynaMol 的五折对比见 [组会汇报](../reports/davis_5fold_group_meeting_20261105.md)。KIBA 正式实验位于 `runs/kiba_sequential_5fold_20261105_012401/`；自动调度已按用户要求取消，不会自动启动 DynaMol；取消状态见该目录的 `status.json`。


cd /data/chenjunbai/dmff/DynaMol-DTA
source .venv/bin/activate

set -o pipefail
mkdir -p runs/davis_gpu_fold0

python train.py \
  --csv davis_processed_300_add_range.csv \
  --esm-dir esm2_embedding_davis \
  --contact-dir /data/chenjunbai/dmff/DMFF-DP1/target_contact_map_davis \
  --device cuda:0 \
  --epochs 100 \
  --batch-size 8 \
  --workers 0 \
  --folds 5 \
  --fold 0 \
  --output runs/davis_gpu_fold0 \
  2>&1 | tee runs/davis_gpu_fold0/train.log

  tail -f runs/davis_gpu_fold0/train.log
