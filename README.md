# 音频命令识别系统 (重构版)

## 项目概述
本项目是一个基于深度学习的音频命令识别系统，可以识别"是"、"否"、"向上"、"向下"等十个基本语音指令。项目支持多种神经网络架构（LSTM、GRU、RNN、CNN）并提供统一的训练和评估框架。

## 项目结构

```
/workspace/
├── data/                    # 数据集目录
│   ├── train/               # 训练数据
│   ├── validation/          # 验证数据
│   └── test/                # 测试数据
├── configs/                 # 配置文件
│   └── config.py            # 统一配置
├── scripts/                 # 脚本文件
│   └── train.py             # 统一训练脚本
├── src/                     # 源代码
│   ├── datasets/            # 数据集相关
│   │   └── audio_dataset.py
│   ├── models/              # 模型定义
│   │   ├── base_model.py
│   │   ├── network.py (LSTM)
│   │   ├── network_gru.py
│   │   ├── network_rnn.py
│   │   └── network_cnn.py
│   └── utils/               # 工具函数
│       ├── trainer.py       # 训练器
│       ├── plot_process.py  # 可视化工具
│       └── plot_training_logs.py  # 通用可视化工具
├── legacy/                  # 旧版代码
├── DATASET_INFO.md          # 数据集与可视化说明
└── README.md
```

## 特性

- **模块化设计**：所有组件都按功能分类组织
- **统一接口**：所有模型都继承自BaseModel
- **统一训练器**：Trainer类处理所有训练逻辑
- **灵活配置**：使用dataclass管理配置参数
- **多种模型支持**：LSTM、GRU、RNN、CNN
- **可视化分析**：提供训练过程可视化工具
- **注意力机制**：时序模型支持注意力机制

## 数据准备

按照以下结构组织您的音频数据：
```
/workspace/data/train/
├── yes/     # "是" 命令音频文件
├── no/      # "否" 命令音频文件
├── up/      # "向上" 命令音频文件
├── down/    # "向下" 命令音频文件
├── left/    # "向左" 命令音频文件
├── right/   # "向右" 命令音频文件
├── on/      # "开" 命令音频文件
├── off/     # "关" 命令音频文件
├── stop/    # "停止" 命令音频文件
└── go/      # "前进" 命令音频文件
```

## 使用方法

### 训练模型

```bash
python scripts/train.py --model lstm --epochs 50 --batch_size 32
```

支持的模型类型：
- `lstm` (默认)
- `gru`
- `rnn`
- `cnn`

### 可视化训练过程

训练完成后，系统会生成CSV日志文件，可以使用可视化工具生成图表：
```bash
# 使用通用可视化脚本
python src/utils/plot_training_logs.py lstm_log_20231201_120000.csv

# 或使用命令行参数
python src/utils/plot_training_logs.py lstm_log_20231201_120000.csv --output my_plot.png --title "LSTM Training"
```

## 配置说明

### 训练参数
- `max_length`: 音频序列最大长度（默认191）
- `n_mfcc`: MFCC特征维度（默认13）
- `input_size`: 输入特征维度（默认13）
- `hidden_size`: 隐藏层维度（默认128）
- `num_layer`: 网络层数（默认2）
- `num_class`: 分类数量（默认10）
- `batch_size`: 批次大小（默认32）
- `num_epochs`: 训练轮数（默认100）
- `learning_rate`: 学习率（默认0.01）

## 主要改进

1. **代码结构**：清晰的模块化结构，便于维护
2. **统一训练流程**：使用统一的Trainer类
3. **配置管理**：使用dataclass管理配置参数
4. **模型一致性**：所有模型都继承自BaseModel
5. **错误处理**：更好的异常处理和回退机制
6. **可视化功能**：提供训练过程分析图表
7. **注意力机制**：在时序模型中引入可选注意力层

## 项目创新点

1. **统一多模型框架**：实现LSTM、GRU、RNN、CNN的统一接口
2. **门控注意力机制**：在时序模型中引入可选注意力层
3. **自适应序列处理**：使用pack_padded_sequence优化变长序列
4. **模块化配置管理**：采用dataclass实现参数集中管理
5. **完整训练框架**：集成训练、验证、保存功能
6. **可视化分析工具**：提供训练过程可视化功能

## 应用场景

- 智能语音助手
- 智能家居控制
- 车载语音系统
- 无障碍技术应用