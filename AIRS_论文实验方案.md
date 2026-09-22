# AIRS 语义分割论文实验计划

## 总体方案

以 Potsdam 和 Vaihingen 六类语义分割为主任务，使用固定的 tile-level 数据划分：

- Train：1083 个 patch
- Val：162 个 patch
- Test：333 个 patch
- Potsdam：936 / 144 / 288
- Vaihingen：147 / 18 / 45
- 输入：1008×1008 RGB + DSM
- 忽略标签：255

所有实验冻结 SAM3 原始参数，只训练语义分割头和启用的新增模块。训练协议统一为 AdamW、batch size 1、初始学习率 `1e-4`、weight decay `1e-4`、20 epochs、水平/垂直翻转、CE + Dice loss，并使用验证集最优 checkpoint 测试。

## 实验矩阵

主结果和消融统一使用以下模型：

| 编号 | RGB | DSM/GMF | DLRA | G-MoE | 目的 |
|---|---|---|---|---|---|
| B0 | ✓ | ✗ | ✗ | ✗ | SAM3 RGB 基线 |
| B1 | ✓ | ✓ | ✗ | ✗ | 验证 GMF/RGB+DSM 效果 |
| B2 | ✓ | ✗ | ✓ | ✗ | 验证 DLRA 独立贡献 |
| B3 | ✓ | ✗ | ✗ | ✓ | 验证 G-MoE 独立贡献 |
| B4 | ✓ | ✓ | ✓ | ✗ | GMF + DLRA |
| B5 | ✓ | ✓ | ✗ | ✓ | GMF + G-MoE |
| Ours | ✓ | ✓ | ✓ | ✓ | 完整模型 |

主模型和 B0/B1 使用 3 个随机种子（2026、2027、2028），报告均值 ± 标准差；其余消融先使用 seed 2026。

当前训练脚本只启用 GMF、关闭 G-MoE，并且没有明确控制 DLRA。因此正式实验前需要补充统一的 variant 配置入口，确保每个实验只启用指定模块。

## 评估指标与结果

每个模型分别报告：

- mIoU：六类 IoU 的算术平均，作为主指标
- Overall Accuracy
- Macro-F1
- 六个类别的 IoU：impervious surface、building、low vegetation、tree、car、clutter
- Potsdam、Vaihingen、合并测试集三种结果
- 混淆矩阵和每类预测样例

所有指标都忽略标签 255。测试集只在验证集选定 checkpoint 后运行一次，不能根据测试结果调参。

G-MoE 的论文描述必须按照当前实现：Router 使用 ViT Block 11 和 Block 32 的低层/高层特征，不宣称使用 variance/frequency 输入。代码中 G-MoE 实际位于 ViT 特征经过 neck 后的 scale=1.0 分支，论文中应表述为 post-encoder neck feature refinement。

## 必须补充的实验工具

建议扩展或新增：

- `scripts/train_airs_semantic.py`
  - 增加 `variant`、`enable_gmf`、`enable_gmoe`、`dlra_rank`、`detail_conv_enabled` 参数
  - 使用统一冻结策略
  - 记录 trainable/total 参数量
  - 保存完整配置、随机种子和训练日志
- `scripts/eval_airs_semantic.py`
  - 加载 best checkpoint
  - 输出分数据集、合并数据集的 OA/mIoU/F1/每类 IoU
  - 保存混淆矩阵和预测 mask
- `scripts/benchmark_airs.py`
  - 统计参数量、训练参数量、单张推理延迟、吞吐量、峰值显存
  - 在同一设备、同一输入尺寸、batch size 1 下比较 B0 与 Ours

正式实验前先完成：数据完整性验证、CPU 小规模 smoke training、所有模块单元测试、checkpoint 加载检查，以及一次完整模型 forward。

## 论文图表产物

至少准备：

1. 主结果表：B0、B1、B4、B5、Ours 在 Potsdam/Vaihingen/合并集上的指标。
2. 消融表：GMF、DLRA、G-MoE 的独立和组合贡献。
3. 效率表：参数量、可训练参数量、延迟、显存。
4. 定性图：RGB、DSM、Ground Truth、Prediction、Error Map。
5. 混淆矩阵：完整模型在两个数据集上的结果。
6. 可选敏感性实验：DLRA rank = 4/8/16，使用单个 seed。

## 关键假设

- 论文主任务仅讨论 AIRS 六类语义分割，不扩展到 SAM3 原始提示分割任务。
- 不加入外部 UNet、DeepLab 或 SegFormer 基线，重点证明三个新增模块的内部贡献。
- 不修改当前 G-MoE 为四类 Router 输入；论文和实验均以当前双特征实现为准。
- 若 GPU 显存不足，优先保持输入尺寸和冻结策略不变，再考虑 AMP 或梯度累积，而不改变不同模型之间的训练协议。
