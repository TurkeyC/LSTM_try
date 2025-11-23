# 项目结构说明

## 重构后结构

```
/workspace/
├── configs/                    # 配置文件
│   └── config.py               # 统一配置管理
├── scripts/                    # 执行脚本
│   └── train.py                # 统一训练脚本
├── src/                        # 源代码
│   ├── datasets/               # 数据集相关
│   │   ├── __init__.py
│   │   └── audio_dataset.py    # 音频数据集类
│   ├── models/                 # 模型定义
│   │   ├── __init__.py
│   │   ├── base_model.py       # 模型基类
│   │   ├── network.py          # LSTM模型
│   │   ├── network_gru.py      # GRU模型
│   │   ├── network_rnn.py      # RNN模型
│   │   └── network_cnn.py      # CNN模型
│   └── utils/                  # 工具函数
│       ├── __init__.py
│       ├── trainer.py          # 统一训练器
│       └── plot_process.py     # 可视化工具
├── legacy/                     # 旧版代码（已归档）
│   ├── main.py
│   ├── main_*.py
│   └── infer_*.py
└── README.md                   # 项目说明
```

## 重构说明

### 1. 代码组织改进
- **src/models/**: 统一管理所有神经网络模型
- **src/datasets/**: 统一管理数据加载和预处理
- **src/utils/**: 统一管理工具函数
- **configs/**: 统一管理配置参数

### 2. 架构改进
- 所有模型都继承自 `BaseModel`，确保API一致性
- 使用统一的 `Trainer` 类处理训练逻辑
- 使用 `dataclass` 管理配置参数

### 3. 功能改进
- 支持多种模型（LSTM、GRU、RNN、CNN）通过统一接口
- 命令行参数支持，便于实验调整
- 更好的错误处理和回退机制

### 4. 代码质量改进
- 类型提示增强
- 更好的文档说明
- 模块化设计，便于扩展和维护

## 使用示例

```bash
# 训练LSTM模型
python scripts/train.py --model lstm --epochs 50

# 训练GRU模型
python scripts/train.py --model gru --epochs 30 --batch_size 64

# 训练CNN模型
python scripts/train.py --model cnn --epochs 20
```