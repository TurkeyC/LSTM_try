import torch
import torch.nn as nn
from src.models.base_model import BaseModel


class CNN(BaseModel):
    def __init__(
        self,
        input_size: int,
        num_class: int,
        device: torch.device,
        dropout: float = 0.3,
        use_attention: bool = False,  # CNN默认不使用注意力机制
        use_pack: bool = False,      # CNN不需要打包序列
    ) -> None:
        super(CNN, self).__init__(
            model_type="CNN",
            input_size=input_size,
            hidden_size=128,  # 占位符，CNN不需要这个参数
            num_layer=1,      # 占位符，CNN不需要这个参数
            num_class=num_class,
            device=device,
            dropout=dropout,
            use_attention=use_attention,
            use_pack=use_pack,
        )
        
        # CNN结构 - 适用于MFCC特征
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_class)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        # x shape: (batch_size, n_mfcc, time_steps) -> (batch_size, 1, n_mfcc, time_steps)
        # 添加通道维度
        if len(x.shape) == 3:
            x = x.unsqueeze(1)  # (batch_size, 1, n_mfcc, time_steps)
        
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)  # flatten
        features = self.dropout(features)
        return self.classifier(features)
