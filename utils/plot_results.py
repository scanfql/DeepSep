import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np

def plot_waveform(mix_path, spk1_path, spk2_path):
    # 1. 加载音频
    mix, _ = torchaudio.load(mix_path)
    s1, _ = torchaudio.load(spk1_path)
    s2, _ = torchaudio.load(spk2_path)
    
    # 转 numpy 方便画图
    mix = mix[0].numpy()
    s1 = s1[0].numpy()
    s2 = s2[0].numpy()
    
    # 2. 创建画布
    plt.figure(figsize=(12, 8))
    
    # 子图 1: 混合音频
    plt.subplot(3, 1, 1)
    plt.title("Mixed Audio (Input)", fontsize=14, fontweight='bold')
    plt.plot(mix, color='gray', alpha=0.7)
    plt.ylim(-1, 1)
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    
    # 子图 2: 说话人 1
    plt.subplot(3, 1, 2)
    plt.title("Separated Speaker 1", fontsize=14, color='blue', fontweight='bold')
    plt.plot(s1, color='blue')
    plt.ylim(-1, 1)
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    
    # 子图 3: 说话人 2
    plt.subplot(3, 1, 3)
    plt.title("Separated Speaker 2", fontsize=14, color='green', fontweight='bold')
    plt.plot(s2, color='green')
    plt.ylim(-1, 1)
    plt.xlabel("Time (samples)")
    plt.grid(True, alpha=0.3)
    
    # 调整布局
    plt.tight_layout()
    plt.savefig("result_visualization.png", dpi=300) # 保存高清图
    print("📊 可视化图表已保存为 result_visualization.png")
    plt.show()

if __name__ == "__main__":
    # 确保你已经运行过 inference.py 并且 results 文件夹里有东西
    plot_waveform(
        mix_path="test_mix.wav", 
        spk1_path="results/spk1.wav", 
        spk2_path="results/spk2.wav"
    )