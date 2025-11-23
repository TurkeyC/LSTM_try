#!/usr/bin/env python3
"""
统一训练脚本，支持多种模型（LSTM、GRU、RNN、CNN）
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import os

# 导入重构后的模块
from src.datasets.audio_dataset import AudioDataset, my_collate
from src.models.base_model import LSTM
from src.models.network_gru import GRU
from src.models.network_rnn import RNN
from src.models.network_cnn import CNN
from src.utils.trainer import Trainer
from configs.config import config


def get_model(model_name: str, cfg):
    """根据模型名称获取对应的模型"""
    if model_name.lower() == 'lstm':
        from src.models.base_model import LSTM
        model = LSTM(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layer=cfg.num_layer,
            num_class=cfg.num_class,
            device=cfg.device
        )
    elif model_name.lower() == 'gru':
        try:
            from src.models.network_gru import GRU
            model = GRU(
                input_size=cfg.input_size,
                hidden_size=cfg.hidden_size,
                num_layer=cfg.num_layer,
                num_class=cfg.num_class,
                device=cfg.device
            )
        except ImportError:
            print("GRU model not found, using LSTM instead")
            from src.models.base_model import LSTM
            model = LSTM(
                input_size=cfg.input_size,
                hidden_size=cfg.hidden_size,
                num_layer=cfg.num_layer,
                num_class=cfg.num_class,
                device=cfg.device
            )
    elif model_name.lower() == 'rnn':
        try:
            from src.models.network_rnn import RNN
            model = RNN(
                input_size=cfg.input_size,
                hidden_size=cfg.hidden_size,
                num_layer=cfg.num_layer,
                num_class=cfg.num_class,
                device=cfg.device
            )
        except ImportError:
            print("RNN model not found, using LSTM instead")
            from src.models.base_model import LSTM
            model = LSTM(
                input_size=cfg.input_size,
                hidden_size=cfg.hidden_size,
                num_layer=cfg.num_layer,
                num_class=cfg.num_class,
                device=cfg.device
            )
    elif model_name.lower() == 'cnn':
        try:
            from src.models.network_cnn import CNN
            model = CNN(
                input_size=cfg.input_size,
                num_class=cfg.num_class,
                device=cfg.device
            )
        except ImportError:
            print("CNN model not found, using LSTM instead")
            from src.models.base_model import LSTM
            model = LSTM(
                input_size=cfg.input_size,
                hidden_size=cfg.hidden_size,
                num_layer=cfg.num_layer,
                num_class=cfg.num_class,
                device=cfg.device
            )
    else:
        raise ValueError(f"Unsupported model type: {model_name}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train audio command recognition model')
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'gru', 'rnn', 'cnn'],
                        help='Model type to train (default: lstm)')
    parser.add_argument('--train_path', type=str, default='./train/',
                        help='Path to training data')
    parser.add_argument('--test_path', type=str, default='./test/',
                        help='Path to test data')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size for training')
    
    args = parser.parse_args()
    
    # 更新配置
    config.model_name = args.model
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    
    print(f"Using device: {config.device}")
    print(f"Training {config.model_name} model with {config.num_epochs} epochs")
    
    # 准备数据集
    print("Loading datasets...")
    train_dataset = AudioDataset(args.train_path, n_mfcc=config.n_mfcc, max_length=config.max_length)
    test_dataset = AudioDataset(args.test_path, n_mfcc=config.n_mfcc, max_length=config.max_length)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        collate_fn=my_collate
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        collate_fn=my_collate
    )
    
    # 获取模型
    model = get_model(args.model, config)
    model = model.to(config.device)
    
    print(f"Model {config.model_name} created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # 创建训练器并开始训练
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        config=config
    )
    
    # 开始训练
    logger = trainer.train()
    
    print("Training completed!")


if __name__ == "__main__":
    main()