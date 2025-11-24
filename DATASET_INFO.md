# 音频命令识别项目 - 数据集与可视化说明

## 1. 数据集存放位置

### 1.1 标准目录结构
您的音频数据集应按照以下结构组织：

```
/workspace/
├── data/
│   ├── train/          # 训练集音频文件
│   │   ├── yes/        # "是" 命令音频
│   │   ├── no/         # "否" 命令音频
│   │   ├── up/         # "向上" 命令音频
│   │   ├── down/       # "向下" 命令音频
│   │   ├── left/       # "向左" 命令音频
│   │   ├── right/      # "向右" 命令音频
│   │   ├── on/         # "开" 命令音频
│   │   ├── off/        # "关" 命令音频
│   │   ├── stop/       # "停止" 命令音频
│   │   └── go/         # "前进" 命令音频
│   ├── validation/     # 验证集音频文件（可选）
│   │   ├── yes/
│   │   ├── no/
│   │   └── ...
│   └── test/          # 测试集音频文件（可选）
│       ├── yes/
│       ├── no/
│       └── ...
```

### 1.2 数据准备步骤
1. 在 `/workspace/` 目录下创建 `data/` 文件夹
2. 在 `data/` 文件夹内创建 `train/` 子文件夹
3. 在 `train/` 内为每个音频命令类别创建子文件夹
4. 将对应类别的音频文件放入相应文件夹

支持的音频格式包括：`.wav`, `.mp3`, `.flac` 等常见格式。

## 2. 训练过程CSV分析图像生成

### 2.1 训练日志文件
训练过程中，系统会自动生成包含以下列的CSV日志文件：
- `epoch`: 训练轮次
- `train_loss`: 训练损失
- `test_loss`: 测试损失
- `accuracy`: 准确率

日志文件默认保存为：`{model_name}_log_{timestamp}.csv`

### 2.2 可视化工具

项目提供了两个可视化脚本：

#### 2.2.1 通用可视化脚本
```bash
python src/utils/plot_training_logs.py <csv_file> [options]
```

**参数说明：**
- `csv_file`: 必需，训练日志CSV文件路径
- `--output`, `-o`: 可选，输出图像文件路径
- `--steps`, `-s`: 可选，绘制的步数限制（默认为全部）
- `--title`, `-t`: 可选，图表标题

**使用示例：**
```bash
# 基本用法
python src/utils/plot_training_logs.py lstm_log_20231201_120000.csv

# 指定输出文件和标题
python src/utils/plot_training_logs.py lstm_log_20231201_120000.csv --output my_lstm_plot.png --title "LSTM Training Process"

# 只显示前50个epoch
python src/utils/plot_training_logs.py lstm_log_20231201_120000.csv --steps 50
```

#### 2.2.2 旧版可视化脚本（已更新为通用版）
```bash
python src/utils/plot_process.py <csv_file> [options]
```

**参数说明：**
- `csv_file`: 必需，训练日志CSV文件路径
- `--output`, `-o`: 可选，输出图像文件路径
- `--steps`, `-s`: 可选，绘制的步数限制（默认为全部）
- `--title`, `-t`: 可选，图表标题

## 3. 完整训练和可视化流程

### 3.1 训练模型
```bash
# 训练LSTM模型
python scripts/train.py --model lstm --epochs 50 --batch_size 32

# 训练GRU模型
python scripts/train.py --model gru --epochs 50 --batch_size 32

# 训练CNN模型
python scripts/train.py --model cnn --epochs 50 --batch_size 32

# 训练RNN模型
python scripts/train.py --model rnn --epochs 50 --batch_size 32
```

### 3.2 生成可视化图表
训练完成后，使用生成的CSV日志文件生成图表：
```bash
python src/utils/plot_training_logs.py lstm_log_20231201_120000.csv
```

## 4. 注意事项

1. **数据集要求**：确保每个类别文件夹中都有足够的音频文件
2. **文件格式**：音频文件应为常见的音频格式，系统会自动进行预处理
3. **日志文件**：训练过程中会自动生成CSV日志文件，用于后续可视化
4. **内存管理**：对于大型数据集，建议适当调整批次大小以避免内存不足

## 5. 常见问题

**Q: 找不到CSV日志文件？**
A: 检查训练是否成功完成，日志文件会保存在项目根目录下。

**Q: 图表显示不正确？**
A: 确保CSV文件包含必需的列：`epoch`, `train_loss`, `test_loss`, `accuracy`。

**Q: 如何比较不同模型的训练效果？**
A: 分别训练不同模型，生成各自的CSV日志文件，然后分别可视化进行比较。