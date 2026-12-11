# SAM3 RDFF 代码规范（论文结构）

## 1. 目标

实现论文的 RGB-DSM Feature Fusion (RDFF)，放在 SAM3 Image Encoder 的 PatchEmbed 之前。RGB 与 DSM 保持分路编码，DSM 不直接拼接到原始 RGB 通道。

## 2. 多尺度融合

RGB 与 DSM 两路分别抽取 1/4、1/8、1/16、1/32 四种空间尺度。每个尺度执行：

1. 拼接对应 RGB/DSM 特征；
2. 用 1×1 卷积融合；
3. 计算通道注意力：全局平均池化和最大池化经共享 MLP 后相加并 Sigmoid；
4. 计算空间注意力：通道平均池化和最大池化拼接，经 7×7 卷积和 Sigmoid；
5. 相乘得到联合注意力，并作残差细化：F_refined = F_fused + A_channel × A_spatial × F_fused。

四个尺度对齐后拼接，形成送往 SAM3 的多尺度融合表示。

## 3. SAM3 输入兼容桥

SAM3 的预训练 PatchEmbed 接受 3 通道 RGB。当前实现将四尺度特征对齐到 1/4 尺度并拼接，再经融合层和零初始化的 1×1 投影映射为 RGB 残差，插值到输入分辨率后加回原 RGB。该投影是保留 SAM3 checkpoint 接口所需的工程桥接；四尺度特征仍参与训练，初始输出与原 RGB 完全一致。

## 4. 输入与训练

- rgb: [B,3,H,W]；dsm: [B,1,H,W]。
- 两者 batch、空间尺寸一致；设备和 dtype 在模块内对齐。
- 全部 RDFF 参数可训练；SAM3 预训练参数保持冻结。
- 缺少 DSM 时允许原 RGB 直通，用于兼容既有单模态调用。
- 对齐或通道错误必须显式报错。

## 5. 验收

测试四尺度 shape、RGB/DSM 同步融合、SAM3 3 通道输出、初始恒等映射、错误输入和反向传播。原始 qkv、PatchEmbed 权重键保持兼容。
