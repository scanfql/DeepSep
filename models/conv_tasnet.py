import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalLayerNorm(nn.Module):
    """
    ConvTasNet 特有的归一化层。
    在 (Batch, Channels, Time) 的维度上，对 Channel 和 Time 维度进行归一化，
    或者只对 Channel 维度归一化。这里实现标准的 Channel-wise LN。
    """
    def __init__(self, channels, eps=1e-8):
        super(GlobalLayerNorm, self).__init__()
        self.eps = eps
        self.norm_dim = 1 # 在 Channel 维度归一化
        self.gamma = nn.Parameter(torch.ones(channels, 1))
        self.beta = nn.Parameter(torch.zeros(channels, 1))

    def forward(self, x):
        # x: [Batch, Channels, Time]
        mean = torch.mean(x, dim=self.norm_dim, keepdim=True)
        var = torch.mean(torch.pow(x - mean, 2), dim=self.norm_dim, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.gamma + self.beta

class TemporalBlock(nn.Module):
    """
    TCN 的基本构建块：
    1x1 Conv -> PReLU -> Norm -> D-Conv -> PReLU -> Norm -> 1x1 Conv
    包含 Residual Path 和 Skip Connection Path
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        # 1. 瓶颈层 (Bottleneck)
        self.conv1x1 = nn.Conv1d(in_channels, out_channels, 1)
        self.prelu1 = nn.PReLU()
        self.norm1 = GlobalLayerNorm(out_channels)

        # 2. 深度可分离卷积 (Depthwise Separable Conv)
        self.d_conv = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            groups=out_channels,
            dilation=dilation,
            padding=padding
        )
        self.prelu2 = nn.PReLU()
        self.norm2 = GlobalLayerNorm(out_channels)

        # 3. 输出投影
        self.conv_out = nn.Conv1d(out_channels, in_channels, 1)
        self.dropout = nn.Dropout(dropout)
        
        # Skip Connection 分支
        self.conv_skip = nn.Conv1d(out_channels, in_channels, 1)

    def forward(self, x):
        residual = x
        
        out = self.norm1(self.prelu1(self.conv1x1(x)))
        out = self.norm2(self.prelu2(self.d_conv(out)))
        out = self.dropout(out)
        
        # 计算残差输出 (输入到下一个 Block)
        res_out = self.conv_out(out) + residual
        
        # 计算跳跃连接输出 (用于最终汇总)
        skip_out = self.conv_skip(out)
        
        return res_out, skip_out

class ConvTasNet(nn.Module):
    def __init__(self, 
                 N=512,    # Encoder/Decoder 的特征维度 (Filterbank size)
                 L=16,     # 卷积核长度 (Kernel size)
                 B=128,    # 分离器中的瓶颈通道数 (Bottleneck channels)
                 H=512,    # 分离器中的卷积通道数 (Hidden channels)
                 P=3,      # 卷积核大小 (Kernel size in TCN)
                 X=8,      # 每个堆叠中的层数 (Layers in each stack)
                 R=3,      # 堆叠次数 (Number of stacks)
                 C=2,      # 说话人数量 (Number of speakers)
                 norm_type="gLN", # gLN or cLN
                 mask_nonlinear='sigmoid'): # 掩码的激活函数
        super(ConvTasNet, self).__init__()
        
        self.N, self.L, self.B, self.H, self.P, self.X, self.R, self.C = N, L, B, H, P, X, R, C
        
        # -------------------------
        # 1. Encoder (编码器)
        # -------------------------
        # 将时域波形转换成特征表示
        self.encoder = nn.Conv1d(1, N, kernel_size=L, stride=L//2, bias=False)
        
        # -------------------------
        # 2. Separator (分离器)
        # -------------------------
        self.layer_norm = GlobalLayerNorm(N)
        self.bottleneck_conv = nn.Conv1d(N, B, 1)
        
        # 构建 TCN (R 个堆叠，每个堆叠 X 层)
        self.tcn_blocks = nn.ModuleList()
        for r in range(R):
            for x in range(X):
                dilation = 2 ** x
                padding = (P - 1) * dilation // 2 # 保持时间维度不变
                self.tcn_blocks.append(
                    TemporalBlock(B, H, P, dilation, padding)
                )
        
        # Mask 生成层
        self.mask_conv = nn.Conv1d(B, C * N, 1)
        
        if mask_nonlinear == 'sigmoid':
            self.mask_nonlinear = nn.Sigmoid()
        elif mask_nonlinear == 'relu':
            self.mask_nonlinear = nn.ReLU()
        
        # -------------------------
        # 3. Decoder (解码器)
        # -------------------------
        self.decoder = nn.ConvTranspose1d(N, 1, kernel_size=L, stride=L//2, bias=False)

    def forward(self, x):
        """
        Args:
            x: 混合波形 [Batch, 1, Time] (例如: [4, 1, 32000])
        Returns:
            est_source: 分离后的波形 [Batch, C, Time]
        """
        # ===========================
        # Step 1: Encoder
        # ===========================
        if x.dim() == 2:
            x = x.unsqueeze(1) # 确保是 [Batch, 1, Time]
            
        w = self.encoder(x) # [Batch, N, T_frames]
        
        # ===========================
        # Step 2: Separator
        # ===========================
        y = self.layer_norm(w)
        y = self.bottleneck_conv(y) # [Batch, B, T_frames]
        
        skip_connection = 0
        for block in self.tcn_blocks:
            y, skip = block(y)
            skip_connection = skip_connection + skip # 累加所有 Block 的 Skip 输出
            
        # 生成 Mask
        masks = self.mask_conv(skip_connection) # [Batch, C*N, T_frames]
        masks = self.mask_nonlinear(masks)
        
        # Reshape masks: [Batch, C, N, T_frames]
        batch_size, _, frames = masks.shape
        masks = masks.view(batch_size, self.C, self.N, frames)
        
        # ===========================
        # Step 3: Masking
        # ===========================
        # w 增加一个维度变为 [Batch, 1, N, T_frames] 以便广播
        w_unsqueezed = w.unsqueeze(1) 
        masked_w = w_unsqueezed * masks # [Batch, C, N, T_frames]
        
        # ===========================
        # Step 4: Decoder
        # ===========================
        est_source = []
        for i in range(self.C):
            # 对每个说话人的特征进行解码
            # masked_w[:, i, :, :] shape is [Batch, N, T_frames]
            decoded = self.decoder(masked_w[:, i, :, :]) 
            est_source.append(decoded)
        
        # 堆叠结果: [Batch, C, Time]
        est_source = torch.cat(est_source, dim=1)
        
        return est_source

# ==========================================
# 测试代码 (Driver Code)
# ==========================================
if __name__ == "__main__":
    # 1. 模拟数据
    batch_size = 2
    seconds = 2
    sr = 8000
    input_audio = torch.randn(batch_size, 1, seconds * sr) # [2, 1, 16000]

    print(f"输入音频形状: {input_audio.shape}")

    # 2. 实例化模型
    # 使用较小的参数以便演示 (实际使用通常 N=512, B=128 等)
    model = ConvTasNet(N=64, L=16, B=32, H=64, P=3, X=4, R=2, C=2)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params:,}")

    # 3. 前向推理
    est_sources = model(input_audio)
    
    print(f"输出音频形状: {est_sources.shape}") # 预期: [2, 2, 16000]

    # 4. 验证维度对齐
    # 由于卷积填充和步长的原因，输出长度可能和输入有微小差异（通常最后几点）
    # 在计算 Loss 前通常需要裁剪对齐
    if est_sources.shape[-1] != input_audio.shape[-1]:
        print("注意：输出长度与输入略有不同，训练时请使用 min_length 进行对齐。")