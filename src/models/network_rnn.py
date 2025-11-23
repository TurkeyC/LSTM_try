import torch
import torch.nn as nn
from src.models.base_model import BaseModel


class RNN(BaseModel):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layer: int,
        num_class: int,
        device: torch.device,
        dropout: float = 0.3,
        use_attention: bool = True,
        use_pack: bool = True,
    ) -> None:
        super(RNN, self).__init__(
            model_type="RNN",
            input_size=input_size,
            hidden_size=hidden_size,
            num_layer=num_layer,
            num_class=num_class,
            device=device,
            dropout=dropout,
            use_attention=use_attention,
            use_pack=use_pack,
        )
        
        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            num_layer,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, num_class)
        
        if use_attention:
            self.attn_score = nn.Linear(hidden_size, 1)

    def forward(self, x, lengths=None):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layer, batch_size, self.hidden_size, device=self.device)
        
        out, _ = self.rnn(x, h0)
        
        # 对于RNN，我们仍然使用最后时间步的输出，但也可以应用注意力机制
        if self.use_attention and lengths is not None:
            # 为RNN实现注意力机制
            out_lengths = lengths
            context = self.apply_attention(out, out_lengths)
        else:
            # 使用最后时间步的输出
            context = out[:, -1, :]
        
        context = self.dropout_layer(context)
        logits = self.fc(context)
        return logits
