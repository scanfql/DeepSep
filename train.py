import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import os

# 1. 导入模型和 Loss
try:
    import sys
    import os
    # 将项目根目录添加到路径，以便导入
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    
    from models.conv_tasnet import ConvTasNet
    from utils.SISNR_PIT_Loss import SISNR_PIT_Loss
    from core.dataset import MixedAudioDataset 
except ImportError as e:
    print("❌ 导入错误：请检查路径和文件名")
    raise e

def train():
    # --- A. 配置参数 ---
    BATCH_SIZE = 2  # 如果电脑卡顿，可以改由 4 改成 2
    LR = 1e-3
    EPOCHS = 10     # 真实数据建议跑多几轮
    
    # --- B. 准备数据 (这是最关键的修改！) ---
    print("正在准备数据...")

    data_roots = [
        "./data/LibriSpeech",
        "./data/AISHELL"
    ]

    # 实例化真实数据集
    train_dataset = MixedAudioDataset(
        data_dirs = data_roots,
        sample_rate=8000
    )
    
    dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # --- C. 初始化模型 ---
    print("正在初始化模型...")
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 使用 Apple Metal (MPS) 加速中...")
    else:
        device = torch.device("cpu")
    print(f"训练设备: {device}")

    model = ConvTasNet(N=64, L=16, B=32, H=64, P=3, X=4, R=2, C=2).to(device)
    loss_fn = SISNR_PIT_Loss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # --- D. 训练循环 ---
    print("🚀 开始训练真实数据...")
    model.train()
    
    best_loss = float('inf') 

    for epoch in range(EPOCHS):
        total_loss = 0
        
        for batch_idx, (mixture, sources) in enumerate(dataloader):
            mixture = mixture.to(device)
            sources = sources.to(device)
            
            estimates = model(mixture)
            
            # 对齐长度
            min_len = min(estimates.shape[-1], sources.shape[-1])
            loss = loss_fn(estimates[..., :min_len], sources[..., :min_len])
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            
            total_loss += loss.item()
            
            # 可选：每10个batch打印一次，看看是不是在动
            if batch_idx % 10 == 0:
                print(f"  Epoch {epoch+1} | Batch {batch_idx} | Current Loss: {loss.item():.2f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Average Loss: {avg_loss:.4f}")
        
        # 保存模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs("../checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "../checkpoints/best_model.pth")
            print(f"🌟 模型已保存 (New Best: {best_loss:.4f})")

if __name__ == "__main__":
    train()