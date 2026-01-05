import torch
import torch.nn as nn
import itertools

class SISNR_PIT_Loss(nn.Module):
    def __init__(self):
        super(SISNR_PIT_Loss, self).__init__()

    def cal_si_snr(self, source, estimate_source, eps=1e-8):
        """
        计算单对信号的 SI-SNR
        Args:
            source: 真实源信号 [Batch, Time]
            estimate_source: 估计源信号 [Batch, Time]
        """
        # 1. 零均值化 (Zero-mean)
        source = source - torch.mean(source, dim=-1, keepdim=True)
        estimate_source = estimate_source - torch.mean(estimate_source, dim=-1, keepdim=True)

        # 2. 计算点积 (Dot product)
        # <s, s_hat> * s / ||s||^2
        dot_product = torch.sum(source * estimate_source, dim=-1, keepdim=True)
        s_energy = torch.sum(source ** 2, dim=-1, keepdim=True) + eps
        
        # 3. 计算投影 (Projection)
        # 投影后的信号 (Target)
        projection = (dot_product / s_energy) * source
        
        # 4. 计算噪声 (Noise)
        noise = estimate_source - projection
        
        # 5. 计算信噪比 (SNR)
        ratio = torch.sum(projection ** 2, dim=-1) / (torch.sum(noise ** 2, dim=-1) + eps)
        si_snr = 10 * torch.log10(ratio + eps)
        
        # 我们通常最小化 Loss，所以返回负的 SI-SNR
        return -torch.mean(si_snr)

    def forward(self, estimates, targets):
        """
        Args:
            estimates: 模型输出 [Batch, Spks, Time]
            targets: 真实标签 [Batch, Spks, Time]
        """
        batch_size, num_spks, time = estimates.shape
        
        # 生成所有可能的排列组合 (例如 2个说话人就是: (0,1) 和 (1,0))
        perms = list(itertools.permutations(range(num_spks)))
        
        losses = []
        for perm in perms:
            # 计算当前排列下的总 Loss
            loss_for_perm = 0
            for i, p in enumerate(perm):
                # i 是模型输出的第i个通道
                # p 是对应的真实标签的第p个通道
                loss_for_perm += self.cal_si_snr(targets[:, p, :], estimates[:, i, :])
            loss_for_perm /= num_spks
            losses.append(loss_for_perm)
        
        # 堆叠所有排列的 Loss: [Batch, num_perms] -> 这里为了简化代码，假设Batch级统一取最小
        # 在实际工程中，通常是在 Batch 维度上分别为每个样本找最小 Loss
        # 下面是一个简化版的 Batch 平均处理：
        total_loss = torch.stack(losses).min(dim=0)[0] 
        
        return total_loss