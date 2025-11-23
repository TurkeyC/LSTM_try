import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from src.models.base_model import BaseModel


class GRU(BaseModel):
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
        super(GRU, self).__init__(
            model_type="GRU",
            input_size=input_size,
            hidden_size=hidden_size,
            num_layer=num_layer,
            num_class=num_class,
            device=device,
            dropout=dropout,
            use_attention=use_attention,
            use_pack=use_pack,
        )
        
        self.gru = nn.GRU(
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

        if self.use_pack and lengths is not None:
            packed = pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.gru(packed, h0)
            out, out_lengths = pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, _ = self.gru(x, h0)
            out_lengths = lengths if lengths is not None else torch.full(
                (batch_size,), out.size(1), device=x.device
            )

        context = self.apply_attention(out, out_lengths)
        context = self.dropout_layer(context)
        logits = self.fc(context)
        return logits

