import torch
from torch.utils.data import Dataset
import torchaudio
import glob
import random
import os

class UniversalAudioDataset(Dataset):
    def __init__(self, data_dirs, sample_rate=8000, chunk_seconds=4.0):
        """
        Args:
            data_dirs: 一个列表，包含所有音频数据的根目录
                       例如: ["./data/LibriSpeech", "./data/AISHELL"]
            sample_rate: 目标采样率
            chunk_seconds: 训练切片长度
        """
        self.sr = sample_rate
        self.chunk_size = int(chunk_seconds * sample_rate)
        
        print(f"🔍 正在扫描音频文件... (路径: {data_dirs})")
        self.all_files = []
        
        # 遍历所有传入的文件夹，寻找 .wav 和 .flac
        for d in data_dirs:
            # 递归搜索
            self.all_files.extend(glob.glob(os.path.join(d, "**/*.wav"), recursive=True))
            self.all_files.extend(glob.glob(os.path.join(d, "**/*.flac"), recursive=True))
            
        # 去除损坏或空的路径
        self.all_files = [f for f in self.all_files if os.path.getsize(f) > 1000]
        
        if len(self.all_files) < 2:
            raise ValueError("❌ 错误：找到的音频文件太少！请检查路径是否正确。")
            
        print(f"✅ 数据集构建完成！总共找到 {len(self.all_files)} 个音频文件。")

    def __len__(self):
        return len(self.all_files)

    def load_audio(self, path):
        waveform, sr = torchaudio.load(path)
        # 重采样
        if sr != self.sr:
            resampler = torchaudio.transforms.Resample(sr, self.sr)
            waveform = resampler(waveform)
        # 转单声道
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        return waveform

    def cut_or_pad(self, waveform):
        channels, time = waveform.shape
        if time >= self.chunk_size:
            # 随机起点裁剪
            start = random.randint(0, time - self.chunk_size)
            return waveform[:, start:start+self.chunk_size]
        else:
            # 填充
            padding = self.chunk_size - time
            return torch.nn.functional.pad(waveform, (0, padding))

    def __getitem__(self, idx):
        # 1. 确定第一个说话人 (Source 1)
        file1 = self.all_files[idx]
        
        # 2. 随机抽取第二个说话人 (Source 2)
        # 必须保证 file2 不等于 file1 (不能自己和自己混合)
        idx2 = random.randint(0, len(self.all_files) - 1)
        while idx2 == idx:
            idx2 = random.randint(0, len(self.all_files) - 1)
        file2 = self.all_files[idx2]
        
        try:
            s1 = self.load_audio(file1)
            s2 = self.load_audio(file2)
            
            s1 = self.cut_or_pad(s1)
            s2 = self.cut_or_pad(s2)
            
            # 3. 混合 (Dynamic Mixing)
            mixture = s1 + s2
            
            # 4. 构建标签
            sources = torch.cat([s1, s2], dim=0)
            
            return mixture, sources
            
        except Exception as e:
            # 如果某个文件坏了，随机换一个索引重试 (增强鲁棒性)
            print(f"⚠️ 读取出错: {e}, 跳过...")
            return self.__getitem__(random.randint(0, len(self.all_files) - 1))