import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # preprocess parameters
    max_length: int = 191
    n_mfcc: int = 13

    # network parameters
    input_size: int = n_mfcc
    hidden_size: int = 128
    num_layer: int = 2
    num_class: int = 8
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 0.01
    
    # training parameters
    model_save_path: str = "./model"
    log_file: str = "./log.csv"
    model_name: str = "lstm"
    
    # device
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    def __post_init__(self):
        self.device = torch.device(self.device)


# 创建默认配置实例
config = Config()
