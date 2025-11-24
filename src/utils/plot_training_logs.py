#!/usr/bin/env python3
"""
通用训练日志可视化脚本
支持从CSV文件生成训练过程的损失和准确率图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import sys
from pathlib import Path

def plot_training_logs(csv_file, output_dir=None, plot_step=None, title=None):
    """
    从CSV文件生成训练过程图表
    
    Args:
        csv_file: 训练日志CSV文件路径
        output_dir: 输出目录，默认为CSV文件所在目录
        plot_step: 绘制的步数限制，默认为全部
        title: 图表标题
    """
    # 检查文件是否存在
    if not os.path.exists(csv_file):
        print(f"错误: 找不到文件 {csv_file}")
        return
    
    # 读取CSV文件
    try:
        log_csv = pd.read_csv(csv_file)
        print(f"成功读取日志文件: {csv_file}")
        print(f"数据形状: {log_csv.shape}")
        print(f"列名: {list(log_csv.columns)}")
    except Exception as e:
        print(f"读取CSV文件失败: {e}")
        return
    
    # 检查必要的列是否存在
    required_columns = ['epoch', 'train_loss', 'test_loss', 'accuracy']
    for col in required_columns:
        if col not in log_csv.columns:
            print(f"错误: CSV文件中缺少列 '{col}'")
            print(f"可用列: {list(log_csv.columns)}")
            return
    
    # 提取数据
    epochs = np.array(log_csv['epoch'])
    train_loss = np.array(log_csv['train_loss'])
    test_loss = np.array(log_csv['test_loss'])
    accuracy = np.array(log_csv['accuracy']) * 100  # 转换为百分比
    
    # 如果没有指定plot_step，使用全部数据
    if plot_step is None:
        plot_step = len(epochs)
    else:
        plot_step = min(plot_step, len(epochs))
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    # 创建图表
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    # 绘制损失曲线
    color_train = 'tab:red'
    color_test = 'tab:blue'
    ax1.set_xlabel('Epoch', fontsize=14)
    ax1.set_ylabel('Loss', color=color_train, fontsize=14)
    
    line1 = ax1.plot(epochs[:plot_step], train_loss[:plot_step], 
                     color=color_train, linewidth=2, label='Train Loss', alpha=0.8)
    line2 = ax1.plot(epochs[:plot_step], test_loss[:plot_step], 
                     color=color_test, linewidth=2, label='Test Loss', alpha=0.8)
    
    ax1.tick_params(axis='y', labelcolor=color_train)
    ax1.grid(True, alpha=0.3)
    
    # 创建第二个y轴用于准确率
    ax2 = ax1.twinx()
    color_acc = 'tab:green'
    ax2.set_ylabel('Accuracy (%)', color=color_acc, fontsize=14)
    
    line3 = ax2.plot(epochs[:plot_step], accuracy[:plot_step], 
                     color=color_acc, linewidth=2, label='Accuracy', alpha=0.8)
    ax2.tick_params(axis='y', labelcolor=color_acc)
    
    # 设置标题
    if title:
        plt.title(title, fontsize=16, pad=20)
    else:
        # 从文件名推断模型类型
        filename = Path(csv_file).stem
        model_name = filename.split('_')[0] if '_' in filename else 'Model'
        plt.title(f'Training Process - {model_name.upper()}', fontsize=16, pad=20)
    
    # 添加图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
    
    # 调整布局
    fig.tight_layout()
    
    # 确定输出文件路径
    if output_dir is None:
        output_dir = os.path.dirname(csv_file)
    
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成输出文件名
    input_filename = Path(csv_file).stem
    output_file = os.path.join(output_dir, f"{input_filename}_plot.png")
    
    # 保存图像
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"图表已保存到: {output_file}")
    
    # 显示图表
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='可视化训练日志')
    parser.add_argument('csv_file', type=str, help='训练日志CSV文件路径')
    parser.add_argument('--output_dir', type=str, default=None, 
                        help='输出图像目录 (默认为CSV文件所在目录)')
    parser.add_argument('--plot_step', type=int, default=None, 
                        help='绘制的步数限制 (默认为全部)')
    parser.add_argument('--title', type=str, default=None, 
                        help='图表标题')
    
    args = parser.parse_args()
    
    plot_training_logs(
        csv_file=args.csv_file,
        output_dir=args.output_dir,
        plot_step=args.plot_step,
        title=args.title
    )

if __name__ == "__main__":
    main()