import streamlit as st
import os
import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np
from inference import separate_audio

# === 页面配置 ===
st.set_page_config(
    page_title="DeepSep - 智能说话人分离系统",
    page_icon="🎙️",
    layout="wide" # 宽屏模式，看起来更专业
)

# === 自定义 CSS (让界面更好看) ===
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
    }
    </style>
    """, unsafe_allow_html=True)

# === 侧边栏 (Sidebar) ===
with st.sidebar:
    st.markdown("# 🎙️")
    st.title("控制面板")
    st.info("💡 本系统基于 Conv-TasNet 深度学习架构，能够从单通道混合音频中分离出两个独立的说话人。")
    
    st.markdown("---")
    st.subheader("模型状态")
    if os.path.exists("best_model.pth"):
        st.success("✅ 模型已加载")
    else:
        st.error("❌ 未检测到模型文件")
        
    st.markdown("---")
    st.caption("中国大学生计算机设计大赛作品")

# === 主界面 ===
st.title("🎙️ 基于深度学习的单通道说话人分离系统")
st.markdown("### Single-channel Speaker Separation System")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. 上传混合音频")
    uploaded_file = st.file_uploader("支持 .wav / .flac 格式", type=["wav", "flac"])

# 用于画图的辅助函数
def plot_waveform(mix_path, spk1_path, spk2_path):
    mix, _ = torchaudio.load(mix_path)
    s1, _ = torchaudio.load(spk1_path)
    s2, _ = torchaudio.load(spk2_path)
    
    mix = mix[0].numpy()
    s1 = s1[0].numpy()
    s2 = s2[0].numpy()
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    
    axs[0].plot(mix, color='gray', alpha=0.8)
    axs[0].set_title('Mixed Audio (Input)', fontsize=10)
    axs[0].set_ylabel('Amp')
    axs[0].grid(True, alpha=0.3)
    
    axs[1].plot(s1, color='#1f77b4')
    axs[1].set_title('Speaker 1 (Output)', fontsize=10)
    axs[1].set_ylabel('Amp')
    axs[1].grid(True, alpha=0.3)
    
    axs[2].plot(s2, color='#2ca02c')
    axs[2].set_title('Speaker 2 (Output)', fontsize=10)
    axs[2].set_ylabel('Amp')
    axs[2].set_xlabel('Time')
    axs[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

# === 逻辑处理 ===
if uploaded_file is not None:
    # 保存上传的临时文件
    temp_path = "temp_upload.wav"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    with col1:
        st.audio(temp_path)
        st.markdown("---")
        # 分离按钮
        process_btn = st.button("🚀 开始分离处理", help="点击开始运行神经网络推理")

    if process_btn:
        if not os.path.exists("best_model.pth"):
            st.error("请先训练模型并生成 best_model.pth！")
        else:
            with st.spinner('🤖 AI 正在进行时域波形分离，请稍候...'):
                try:
                    # 1. 调用分离函数
                    # 注意：output_dir 最好固定，方便读取
                    separate_audio(temp_path, output_dir="results")
                    
                    # 2. 展示结果区域
                    st.success("✨ 分离完成！")
                    
                    # 结果布局
                    res_col1, res_col2 = st.columns(2)
                    
                    with res_col1:
                        st.markdown("#### 👤 说话人 A")
                        st.audio("results/spk1.wav")
                        
                    with res_col2:
                        st.markdown("#### 👤 说话人 B")
                        st.audio("results/spk2.wav")
                    
                    # 3. 展示可视化波形
                    st.markdown("---")
                    st.subheader("📊 波形对比分析")
                    fig = plot_waveform(temp_path, "results/spk1.wav", "results/spk2.wav")
                    st.pyplot(fig)
                    
                except Exception as e:
                    st.error(f"发生错误: {e}")