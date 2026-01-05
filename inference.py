import torch
import torchaudio
import os
import sys

# 将项目根目录添加到路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.conv_tasnet import ConvTasNet

def separate_audio(input_path, output_dir="results"):
    # 1. 配置与加载模型 (必须与训练时的参数完全一致！)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 使用 Apple Metal (MPS) 加速中...")
    else:
        device = torch.device("cpu")
    model = ConvTasNet(N=64, L=16, B=32, H=64, P=3, X=4, R=2, C=2) 
    
    # 加载你训练好的权重
    model_path = os.path.join(os.path.dirname(__file__), "../checkpoints/best_model.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("✅ 模型加载成功")
    else:
        print(f"❌ 找不到 {model_path}，请检查路径")
        return

    model.to(device)
    model.eval() # 切换到评估模式

    # 2. 读取音频
    mix, sr = torchaudio.load(input_path)
    # 如果是立体声，转单声道
    if mix.shape[0] > 1:
        mix = torch.mean(mix, dim=0, keepdim=True)
    
    mix = mix.to(device)

    # 3. 前向推理
    with torch.no_grad():
        # 增加 Batch 维度 [1, 1, T]
        mix_input = mix.unsqueeze(0)
        estimated_sources = model(mix_input) # 输出 [1, 2, T]

    # 4. 保存结果
    os.makedirs(output_dir, exist_ok=True)
    est_sources = estimated_sources.cpu().squeeze(0) # [2, T]
    
    # 保存说话人 1
    torchaudio.save(f"{output_dir}/spk1.wav", est_sources[0].unsqueeze(0), sr)
    # 保存说话人 2
    torchaudio.save(f"{output_dir}/spk2.wav", est_sources[1].unsqueeze(0), sr)
    
    print(f"🎉 分离完成！结果已保存在 {output_dir} 文件夹")

# 测试一下
if __name__ == "__main__":
    # 找一个测试文件路径填在这里
    separate_audio("test_mix.wav")