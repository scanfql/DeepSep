import torch
import torchaudio
import glob
import os

def create_mix_audio(spk1_dir, spk2_dir, output_path="test_mix.wav", target_sr=8000):
    # 1. 自动寻找音频文件 (找文件夹里的第一个wav或flac)
    files1 = glob.glob(os.path.join(spk1_dir, "**/*.flac"), recursive=True) + \
             glob.glob(os.path.join(spk1_dir, "**/*.wav"), recursive=True)
    files2 = glob.glob(os.path.join(spk2_dir, "**/*.flac"), recursive=True) + \
             glob.glob(os.path.join(spk2_dir, "**/*.wav"), recursive=True)

    if not files1 or not files2:
        print("❌ 错误：在 spk1 或 spk2 文件夹里没找到音频文件！")
        return

    file1 = files1[0] # 随便取第一个
    file2 = files2[0] # 随便取第一个
    
    print(f"正在混合:\n 🎵 说话人A: {file1}\n 🎵 说话人B: {file2}")

    # 2. 加载音频
    s1, sr1 = torchaudio.load(file1)
    s2, sr2 = torchaudio.load(file2)

    # 3. 重采样 (必须变成 8000Hz，因为你的模型是按 8k 训练的)
    if sr1 != target_sr:
        s1 = torchaudio.transforms.Resample(sr1, target_sr)(s1)
    if sr2 != target_sr:
        s2 = torchaudio.transforms.Resample(sr2, target_sr)(s2)

    # 转单声道
    if s1.shape[0] > 1: s1 = torch.mean(s1, dim=0, keepdim=True)
    if s2.shape[0] > 1: s2 = torch.mean(s2, dim=0, keepdim=True)

    # 4. 长度对齐 (裁剪到较短的那个)
    min_len = min(s1.shape[1], s2.shape[1])
    s1 = s1[:, :min_len]
    s2 = s2[:, :min_len]

    # 5. 混合 (简单的相加)
    # 稍微缩小一点音量，防止相加后爆音(Clipping)
    mix = (s1 + s2) * 0.5 

    # 6. 保存
    torchaudio.save(output_path, mix, target_sr)
    print(f"✅ 混合完成！已保存为: {output_path}")

if __name__ == "__main__":
    # 直接用你 data 目录下的现有文件
    create_mix_audio(
        spk1_dir="./data/spk1", 
        spk2_dir="./data/spk2"
    )