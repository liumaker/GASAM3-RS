# SAM3 G-MoSE 代码规范（论文结构）

## 1. 插入位置与路由粒度

论文在 SAM3 Image Encoder 的每个 Transformer block 的 MLP 后插入一个 G-MoSE。32 个 blocks 均独立拥有专家参数和路由器；不得把它合并成 Image Encoder 或 FPN 后的单个模块，也不从固定 block 取跨层特征。

每个 block 的路由输入是该层特征图统计：

- 全局平均池化得到 z ∈ R^C；
- 对每个通道的空间方差取平均，得到一个标量 s_var；
- 沿通道平均特征后做 2-D DFT，计算预设高频区域能量占总频谱能量的比例 s_freq；
- 标准化 [s_var, s_freq]，与 z 拼接后送入 LayerNorm 和 MLP。

路由在每张特征图级别进行，Top-3 of 4 后仅在选中的三个分数上做 Softmax，未选中权重为零。

## 2. 四个多尺度专家

每个 block 有 4 个互相独立、结构相同的专家。每个专家：

1. 通过标准卷积分支和 max-pooling 高通分支进行 High-Frequency Enhancement；
2. 对增强特征并行执行 3×3、5×5、7×7 卷积；
3. 拼接三个分支，使用 1×1 卷积融合；
4. 使用 LayerNorm 和 GELU 得到专家输出。

按路由权重加权求和，并在 Transformer block 的 MLP 输出之后通过残差连接加入特征流。

SAM3 的通道维度为 1024，当前实现以共享瓶颈和 depthwise 多核卷积分支降低每层四专家带来的参数与计算量；该效率实现保留四个并行感受野、HFE、路由统计及 Top-3 机制。

## 3. 边界

- 不使用 Block 11/21/32 的固定取层路由，也不使用 uncertainty map。
- 不改 SAM3 的 32 层深度及 global/window attention 分配。
- G-MoSE 的输入为本 block 特征，不需要跨层投影或插值。
- 冻结预训练 SAM3 时，G-MoSE 专家和路由器保持可训练。

## 4. 验收

检查每层都有 4 个专家；路由恰好 3 个非零权重且权重和为 1；方差和高频能量参与路由；专家包含 3/5/7 核和 HFE；输出 shape 不变且梯度可回传。
