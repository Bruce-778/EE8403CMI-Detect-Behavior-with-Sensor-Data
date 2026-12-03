# 特征表达优化记录

## R0：错误分析与实验协议

上一轮蒸馏的 IMU-only 五折均值 0.789415，比原始 0.787194 提升 0.002221。
原始输入路由分数未变。原始 IMU OOF 的眉毛/睫毛、耳上/颈部等动作混淆较多；
优先测试动作阶段建模与跨受试者特征约束。所有结果是开发 CV，不是线上成绩。

固定 `configs/folds.csv`（8,151 sequences，81 subjects，fingerprint
`51ee93e4d6f817c10c143d203bbb4a4195dcf3b080b096585c230e0bf117c1f8`）。
原始同折 A 权重 warm start，复用 GPU 训练保存的精确预处理与输入缓存；不 refit。
两种方法分别测试，B 冻结；训练输入先验证原始 CSV SHA256。
复用上一轮已经完成且逐项核对参数/源权重/预处理/预测的监督微调作为对照。
新头初始化后恢复 Torch RNG，保证共享 dropout 随机流与对照一致。

共同预算：lr=1e-4、batch=64、最多 8 epochs、early stopping patience=3、seed=42+fold，
原始传感器 dropout，禁用 Mixup；原始 epoch 0 也参与 checkpoint 选择。
先固定 fold 0 筛选；只有超过同预算对照才扩展五折。五折扩展锁定参数，不逐折调参。
记录每折分数、均值和样本标准差、完整 OOF，以及 observed/aux_dropout50/imu_only 固定场景。
本轮保存本地 Git commit，不 push、不提交线上比赛。

R0 已完成：66 项现有与新增检查全部通过，包含两种新方法的实际小数据训练、
checkpoint 恢复和原始推理兼容性。真实 fold 0 输入的两个 CSV SHA256 已匹配，
冻结缓存和旧微调对照复用核验通过，正在进行 R1 实际训练。

## R1：动作阶段感知 CNN（实现与筛选）

方法来自[Yamato Arai 模型中的阶段预测与注意力设计](https://github.com/Yamato-Arai/kaggle-cmi-detect-behavior-2nd-place-solution/blob/main/model.py)。
本项目实现为原始 IMU 编码器上的小型残差适配，不等同于该队伍完整方案。
训练 behavior 合并为移动/到位/执行三个阶段；逐帧标签按 counter 排序，尾部裁剪、左 padding
与传感器完全一致。训练文件中仅提取当前 fold 的 train 序列；全部 validation phase=-100。
阶段目标通过各卷积主路径的相同 kernel/stride/padding 聚合为软分布，辅助 CE 权重 0.1。
该目标是主路径输入计数；残差捷径的感受野更短，没有宣称它是精确物理分段。
网络从传感器预测阶段概率，结合可学习时间注意力得到三段池化特征；
零初始化适配层把特征加回原始 mean/max 表示，确保 epoch 0 与原始模型一致。
模型 forward 不读取真实 behavior、gesture 或 subject，验证 loader 不含训练阶段标签。

这只是短程 warm-start 筛选。新头只有有限训练时间，失败不能说明从头训练的阶段模型无效。
配置：`configs/representation.json`；入口：`scripts/train_representation.py --method phase`。
检查：阶段标签对齐、padding/空序列、无 oracle 推理、共享随机流、实际训练及 checkpoint 恢复。
实际结果与保留决定将在运行完成后追加，不能将未完成的实验写成提升。

**R1 实际结果：无收益，不扩展五折。** fold 0 原始与同预算微调对照均为 0.775652；
阶段模型 epoch 1/2/3 分别 0.766609、0.772043、0.772144，early stopping 后选回 epoch 0。
阶段辅助 loss 从 1.1003 降到 0.9961，训练正常但动作分类没有超过起点。
起点概率与原始保存结果通过容差及 argmax 核对；真实来源权重保留。
训练集 6,524 sequences、439,385 个有效帧：移动 158,861、到位 75,504、执行 205,020；
各阶段出现在 6,522/6,524/6,523 条序列中，失败并非裁剪后只剩单阶段。
保留方法与失败记录，当前模型不替换。该结论仅适用于本次低学习率短程残差适配；
随机阶段头尚未充分学习，不排除阶段头先预热或从头训练的价值。
紧凑证据：`results/representation_pilot_v1_phase.json`；逐轮曲线与预测：
`outputs/representation/pilot_v1/phase/imu/fold_0/`。完成后单独本地 commit。

## R2：跨 subject 监督对比学习（实现与筛选）

参考[SupCon 原论文](https://arxiv.org/abs/2004.11362)，针对 subject-wise 验证改为：
同 gesture 且不同 subject 为正对，不同 gesture 为负对；同 subject 同类与自身不进入分母。
原始 mean/max embedding 做 L2 normalization，不增加推理头；temperature=0.1、辅助权重 0.05。
无正对的 anchor 跳过，记录每轮具有跨 subject 正对的 anchor 比例；subject 仅用于训练 loss。
保持相同随机 batch、预算和对照，不改变采样器，也不与阶段 loss 或蒸馏同时启用。
这是一项需要验证的 SupCon 改写，论文并未证明它在本比赛上的收益。
入口：`scripts/train_representation.py --method cross_subject_supcon`。
检查：正负对定义、梯度、无正对 batch、训练/验证隔离、实际训练和原始推理兼容性。
实际结果与保留决定将在运行完成后追加。

**R2 实际结果：无收益，不扩展五折。** 第 0 折 epoch 1/2/3 分数为
0.771072、0.772720、0.773296，仍低于原始及普通微调对照 0.775652，最终选择 epoch 0。
跨 subject 正对的 anchor 占比在前两轮为 95.55%/95.37%，对比 loss 2.9433→2.9339。
优化正常、有足够的正对，但该短程目标没有提高 held-out subject 分类；不将 loss 下降当作效果提升。
保存 `results/representation_pilot_v1_cross_subject_supcon.json` 和该目录下全部逐轮曲线/预测；
单独本地 commit，当前模型不替换。本次没有尝试新的采样器或改动温度/权重扫参。

## R3：冻结原始编码器的阶段适配（根据 R1 调整）

R1 同时更新已有表示与随机新头，短程 low-LR 训练没有超过起点。下一步把已有 IMU
编码器和分类器完全冻结（包括 BN moments、dropout），仅训练阶段预测、注意力和残差适配层。
新头 lr=1e-3，最多 8 epochs、patience=3；保留 train-only sensor dropout 和原始 epoch 0 选择。
与 R1 相比，训练范围与学习率都改变，不能把两者差异单独归因于阶段监督。

因此新增**配对对照**：相同阶段注意力结构、同一初始化/随机流/预算，阶段辅助权重分别为
0（`phase_adapter_control`）与 0.1（`phase_adapter`）。对照仍有阶段形状的注意力，
但没有 behavior 辅助监督；这能区分残差适配本身与真实阶段监督的作用。
每次 checkpoint 与训练结束都精确核对原始 encoder/classifier 全部参数和 buffers 未改变。
只有该阶段适配超过配对对照才按原协议扩展五折；此时仍与原始、普通微调及上一轮蒸馏比较。

```powershell
python -s -u scripts/train_representation.py --method phase_adapter_control --output-dir outputs/representation/adapter_pilot_v1 --name representation_adapter_pilot_v1
python -s -u scripts/train_representation.py --method phase_adapter --output-dir outputs/representation/adapter_pilot_v1 --name representation_adapter_pilot_v1
```

实际结果待完成后追加。R1/R2 的原始配置及实现已分别保存在当次 Git commit，
后续新增的配置字段不覆盖它们的既有 JSON 和训练目录。

R3 实现检查完成：新增冻结范围与权重为 0 的配对控制，经 5 项表示学习检查通过；
其中实际跑过 full phase、SupCon、frozen control、frozen phase 四种训练/恢复路径，
冻结两组都精确核对 encoder/classifier 参数和 BN buffers，原始文件哈希保持不变。

**R3 对照臂已完成：** 冻结原始模型，仅新增适配层且不加阶段 CE；
fold 0 三轮为 0.772015、0.768724、0.773900，最终保留起点 0.775652。
实际只训练 56,070 个新增参数，原始参数和 buffers 在训练过程中保持精确一致。
保存 `results/representation_adapter_pilot_v1_phase_adapter_control.json`；配对阶段臂继续使用相同结构、
预算和初始化，仅将阶段 CE 权重设为 0.1。对照完成后单独本地 commit。

**R3 阶段臂已完成：仍无分类收益。** fold 0 三轮为 0.770883、0.767808、0.773354，
与对照一样保留原始 0.775652。阶段 loss 从 0.9180 降到 0.6289；
新头确实学到了辅助任务，但没有提高 gesture 验证分数，不能把它描述为模型提升。
保存 `results/representation_adapter_pilot_v1_phase_adapter.json`。
按预先规定停止这一短程配置，不扩展五折，也不继续扫阶段权重或对比学习温度。

## R4：多传感器分支的评价目标对齐

R1–R3 都没有超过第 0 折起点，说明本轮短程表示损失没有找到收益。
转向当前实际路由主要使用的 B 分支，单独调整监督目标的相对权重。
官方评分包含 BFRB 二分类和合并非目标子类后的 9 类 macro F1；
原始 18 类 CE 仍要求区分十个非目标动作。本次把这项 CE 的权重从 **1 降为 0.25**，
保留原来的 9 类 CE 权重 0.5、binary BCE 权重 0.1、label smoothing=0.03。
保留 18 类监督及原来的 18 类 argmax 推理，避免训练为纯 9 类目标却按 18 类决策的不一致。
这只是更接近评价目标的 surrogate loss，不能声称直接优化了离散 F1。

新增 B 的普通微调控制（18 类权重=1）和目标对齐微调（0.25）；
同起点、同 fold、同 dropout、lr=1e-4、batch=64、最多 8 epochs、patience=3。
不新增模型参数、不改预处理或验证标签分布，也不同时加阶段监督/蒸馏/对比 loss。
默认 18 类权重仍为 1，原有权重及推理行为保持一致。
检查该修改只降低非目标子类惩罚，不缩放整个监督目标；实际执行 B 的两组训练/恢复路径。
先跑固定 fold 0，只有超过配对控制才锁定这项参数进行五折。

```powershell
python -s -u scripts/train_representation.py --method metric_finetune_control --model multisensor --output-dir outputs/representation/metric_pilot_v1 --name representation_metric_pilot_v1
python -s -u scripts/train_representation.py --method metric_finetune --model multisensor --output-dir outputs/representation/metric_pilot_v1 --name representation_metric_pilot_v1
```

配置及每轮曲线保留，完成后追加真实分数与保留决定并分别本地 commit。

**R4 B 普通微调控制已完成：** 源 fold 0 为 0.843238，三轮 0.840210、0.831558、0.834640，
最终仍保留 epoch 0。对应起点概率、原始数据 SHA256、冻结预处理和固定验证序列已核对。
记录：`results/representation_metric_pilot_v1_multisensor_metric_finetune_control.json`。
该结果仅是 B 的第 0 折对照，不能与 0.852029 的五折路由均值直接比较。

**R4 目标对齐微调已完成：没有超过起点。** 三轮分数为 0.840685、0.832018、0.837565；
最终保留原始 0.843238。训练后的最佳分数比普通微调最佳值高 0.000475，
但两者都低于起点，不构成替换模型的理由。保存
`results/representation_metric_pilot_v1_multisensor_metric_finetune.json`，不扩展五折。

## 本轮汇总与决定

以下全部使用相同 fold 0 的 1,627 条 held-out sequences；“训练后最佳”不含 epoch 0。
每组最多 8 epochs，但均在 3 epochs 后 early stopping。表内是开发筛选分数，不是线上或五折均值。

| 尝试 | 分支 | 起点 | 训练后最佳 | 最终选择 |
| --- | --- | ---: | ---: | --- |
| 阶段感知 CNN | IMU | 0.775652 | 0.772144 | 原始 epoch 0 |
| 跨 subject SupCon | IMU | 0.775652 | 0.773296 | 原始 epoch 0 |
| 冻结阶段适配、不加阶段 CE（控制） | IMU | 0.775652 | 0.773900 | 原始 epoch 0 |
| 冻结阶段适配、阶段 CE=0.1 | IMU | 0.775652 | 0.773354 | 原始 epoch 0 |
| 普通微调、18 类权重=1（控制） | 多传感器 | 0.843238 | 0.840210 | 原始 epoch 0 |
| 目标对齐微调、18 类权重=0.25 | 多传感器 | 0.843238 | 0.840685 | 原始 epoch 0 |

**决定：保留已有最佳方案，本轮没有新的性能提升证据。** 本轮四种优化及两个新增控制均已完成，
不是训练崩溃，而是验证不支持替换。上一轮蒸馏离线候选继续保留；本轮没有叠加这些损失到蒸馏权重上。
不为未通过筛选的短程配置重复跑五折，不更新推理包，不新增线上提交，也不 push。

最终 68 项检查通过。另对六组真实结果重新读取 checkpoint 和预测，核对：
固定 folds、精确 train IDs/subjects、原始预处理、1,627 条验证覆盖、概率与官方指标；
六组最终 checkpoint 的全部原始参数与 buffers 均与其来源精确相等，新增阶段头不改变起点分类。
两个起点权重的 SHA256 保持一致，已上线 ZIP SHA256 仍为
`e7af6cd296b54d75cdd9c135f36d78b7dd684dee4437975401722548b8720e19`。
汇总核验保存 `results/representation_study_v1.json`，完整曲线和预测保存在各 `outputs/representation/` 目录。
方法实现、每个已完成的尝试和最终检查分别本地 Git commit。

**适用范围：** 这里只排除了这些 seed/预算/初始化下的短程后训练配置。
不说明动作阶段或对比学习从头训练无效，也没有估计独立 holdout/线上提升。
同一个 fold 0 被多次用于开发筛选，结果不能当作独立确认。
更大幅度的下一步应优先测试完整 ToF 空间编码及阶段模型的充分训练，
配对重训练控制、固定参数后再补齐五折；当前记录没有把这些尚未进行的训练列为已完成。
