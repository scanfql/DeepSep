# DeepSep - 智能说话人分离系统 🎙️

基于深度学习的单通道说话人分离系统，采用经典的 **Conv-TasNet** 架构实现。

## 🚀 项目结构

- `app.py`: Streamlit Web 交互界面。
- `models/`: 存放模型架构定义（如 `conv_tasnet.py`）。
- `core/`: 存放核心业务逻辑（训练 `train.py`、推理 `inference.py`、数据加载 `dataset.py`）。
- `utils/`: 存放损失函数、绘图等工具脚本。
- `checkpoints/`: 存放训练好的权重文件 `best_model.pth`。
- `data/`: 存放训练和测试音频数据。
- `results/`: 存放分离后的结果音频。

## 🛠️ 环境准备

建议使用 Conda 创建虚拟环境：

```bash
conda create -n deepsep python=3.10
conda activate deepsep
pip install -r requirements.txt
```

## 💻 使用方法

### 1. 启动 Web 应用
```bash
bash start_web.sh
```
然后在浏览器访问 `http://localhost:8501`。

### 2. 训练模型
```bash
python core/train.py
```

### 3. 命令行推理
```bash
python core/inference.py
```

## 🏆 参赛信息
- **作品名称**：基于深度学习的单通道说话人分离系统
- **核心算法**：Conv-TasNet
- **开发语言**：Python / PyTorch
