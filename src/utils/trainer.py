import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import os
from datetime import datetime


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        config: Any,
        criterion: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.optimizer = optimizer or torch.optim.Adam(
            model.parameters(), lr=config.learning_rate
        )
        self.logger = {"epoch": [], "train_loss": [], "test_loss": [], "accuracy": []}
        
        # 创建模型保存目录
        os.makedirs(config.model_save_path, exist_ok=True)

    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        train_losses = []
        total_step = len(self.train_loader)
        
        for i, (mfcc, label, mfcc_size) in enumerate(self.train_loader):
            # 数据预处理
            mfcc = mfcc.squeeze().transpose(1, 2).to(self.config.device)
            label = label.to(self.config.device)
            
            # 前向传播
            output = self.model(mfcc)
            loss = self.criterion(output, label)
            
            # 记录损失
            train_losses.append(loss.item())
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if i % 10 == 0:
                print(
                    f"Epoch [{epoch}/{self.config.num_epochs}], Step [{i}/{total_step}], Loss: {loss.item():.4f}"
                )
        
        return np.mean(train_losses)

    @torch.no_grad()
    def evaluate(self) -> tuple:
        """评估模型"""
        self.model.eval()
        test_losses = []
        correct = 0
        total = 0
        
        for i, (mfcc, label, mfcc_size) in enumerate(self.test_loader):
            mfcc = mfcc.squeeze().transpose(1, 2).to(self.config.device)
            label = label.to(self.config.device)
            
            output = self.model(mfcc)
            loss = self.criterion(output, label)
            test_losses.append(loss.item())
            
            _, predicted = torch.max(output.data, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

        accuracy = correct / total
        print(f"Test Accuracy of the model: {100 * accuracy:.2f} %")
        
        return np.mean(test_losses), accuracy

    def train(self):
        """完整训练流程"""
        print(f"Starting training with {self.config.model_name} model...")
        
        for epoch in range(self.config.num_epochs):
            # 训练
            train_loss = self.train_epoch(epoch)
            
            # 评估
            test_loss, accuracy = self.evaluate()
            
            # 记录日志
            self.logger["epoch"].append(epoch)
            self.logger["train_loss"].append(train_loss)
            self.logger["test_loss"].append(test_loss)
            self.logger["accuracy"].append(accuracy)
            
            # 保存模型
            model_path = f"{self.config.model_save_path}/model_{self.config.model_name}_{epoch}.pth"
            torch.save(self.model, model_path)
            
            print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        # 保存训练日志
        df = pd.DataFrame(self.logger)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = f"{self.config.model_name}_log_{timestamp}.csv"
        df.to_csv(log_path, index=False)
        print(f"Training completed. Logs saved to {log_path}")
        
        return self.logger