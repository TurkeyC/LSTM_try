import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Optional


class BaseModel(nn.Module):
    """所有模型的基类"""
    def __init__(
        self,
        model_type: str,
        input_size: int,
        hidden_size: int,
        num_layer: int,
        num_class: int,
        device: torch.device,
        dropout: float = 0.3,
        use_attention: bool = True,
        use_pack: bool = True,
    ) -> None:
        super(BaseModel, self).__init__()
        self.model_type = model_type
        self.num_layer = num_layer
        self.hidden_size = hidden_size
        self.device = device
        self.use_attention = use_attention
        self.use_pack = use_pack
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def apply_attention(self, out, out_lengths):
        """应用注意力机制"""
        if self.use_attention:
            max_len = out.size(1)
            mask = (
                torch.arange(max_len, device=out.device)[None, :] < out_lengths[:, None]
            )
            scores = self.attn_score(out).squeeze(-1)
            scores = scores.masked_fill(~mask, float("-inf"))
            attn_weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            context = torch.sum(out * attn_weights, dim=1)
        else:
            indices = (out_lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(2))
            context = out.gather(1, indices).squeeze(1)
        
        return context


class LSTM(BaseModel):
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
        super(LSTM, self).__init__(
            model_type="LSTM",
            input_size=input_size,
            hidden_size=hidden_size,
            num_layer=num_layer,
            num_class=num_class,
            device=device,
            dropout=dropout,
            use_attention=use_attention,
            use_pack=use_pack,
        )
        
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layer,
            batch_first=True,
            dropout=dropout if num_layer > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, num_class)
        
        if use_attention:
            self.attn_score = nn.Linear(hidden_size, 1)

    def forward(self, x, lengths=None):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layer, batch_size, self.hidden_size, device=self.device)
        c0 = torch.zeros(self.num_layer, batch_size, self.hidden_size, device=self.device)

        if self.use_pack and lengths is not None:
            packed = pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed, (h0, c0))
            out, out_lengths = pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, _ = self.lstm(x, (h0, c0))
            out_lengths = lengths if lengths is not None else torch.full(
                (batch_size,), out.size(1), device=x.device
            )

        context = self.apply_attention(out, out_lengths)
        context = self.dropout_layer(context)
        logits = self.fc(context)
        return logits