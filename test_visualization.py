#!/usr/bin/env python3
"""
测试可视化功能的脚本
创建一个模拟的训练日志CSV文件并测试可视化功能
"""

import pandas as pd
import numpy as np
import os

def create_sample_log():
    """创建一个示例训练日志CSV文件用于测试"""
    # 生成模拟数据
    epochs = list(range(20))
    train_loss = [1.0 - 0.03*i + np.random.normal(0, 0.02) for i in epochs]
    test_loss = [1.1 - 0.025*i + np.random.normal(0, 0.03) for i in epochs]
    accuracy = [0.3 + 0.04*i + np.random.normal(0, 0.01) for i in epochs]
    
    # 确保数值在合理范围内
    train_loss = [max(0.05, min(1.5, x)) for x in train_loss]
    test_loss = [max(0.05, min(1.5, x)) for x in test_loss]
    accuracy = [max(0.1, min(0.95, x)) for x in accuracy]
    
    # 创建DataFrame
    df = pd.DataFrame({
        'epoch': epochs,
        'train_loss': train_loss,
        'test_loss': test_loss,
        'accuracy': accuracy
    })
    
    # 保存为CSV文件
    csv_file = 'sample_training_log.csv'
    df.to_csv(csv_file, index=False)
    print(f"示例训练日志已创建: {csv_file}")
    print(f"数据形状: {df.shape}")
    print(f"前5行数据:")
    print(df.head())
    
    return csv_file

def test_visualization():
    """测试可视化功能"""
    csv_file = create_sample_log()
    
    print("\n" + "="*50)
    print("测试可视化功能")
    print("="*50)
    
    # 导入可视化函数
    try:
        from src.utils.plot_training_logs import plot_training_logs
        print("成功导入可视化函数")
        
        # 测试可视化
        output_file = 'sample_training_plot.png'
        plot_training_logs(
            csv_file=csv_file,
            output_file=output_file,
            title="Sample Training Process"
        )
        
        print(f"\n可视化图表已生成: {output_file}")
        
        # 检查文件是否存在
        if os.path.exists(output_file):
            print("✓ 图表文件生成成功")
        else:
            print("✗ 图表文件生成失败")
            
    except ImportError as e:
        print(f"导入可视化函数失败: {e}")
        print("尝试使用命令行方式...")
        
        # 使用命令行方式测试
        os.system(f"python src/utils/plot_training_logs.py {csv_file} --output sample_cmd_plot.png --title 'Sample Training Process'")
        
    except Exception as e:
        print(f"可视化过程中出现错误: {e}")

if __name__ == "__main__":
    test_visualization()