# 音频命令识别系统 (重构版)

## 项目结构

```
/workspace/
├── configs/          # 配置文件
│   └── config.py     # 统一配置
├── scripts/          # 脚本文件
│   └── train.py      # 统一训练脚本
├── src/              # 源代码
│   ├── datasets/     # 数据集相关
│   │   └── audio_dataset.py
│   ├── models/       # 模型定义
│   │   ├── base_model.py
│   │   ├── network.py (LSTM)
│   │   ├── network_gru.py
│   │   ├── network_rnn.py
│   │   └── network_cnn.py
│   └── utils/        # 工具函数
│       └── trainer.py
└── README.md
```

## 特性

- **模块化设计**：所有组件都按功能分类组织
- **统一接口**：所有模型都继承自BaseModel
- **统一训练器**：Trainer类处理所有训练逻辑
- **灵活配置**：使用dataclass管理配置参数
- **多种模型支持**：LSTM、GRU、RNN、CNN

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

## 主要改进

1. **代码结构**：清晰的模块化结构，便于维护
2. **统一训练流程**：使用统一的Trainer类
3. **配置管理**：使用dataclass管理配置参数
4. **模型一致性**：所有模型都继承自BaseModel
5. **错误处理**：更好的异常处理和回退机制