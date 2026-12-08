import torch
import torch.nn as nn


class SeriesEmbedding(nn.Module):
    """Embed each variate history and optional calendar histories as tokens."""

    def __init__(self, seq_len, d_model, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        x = x.transpose(1, 2)
        # x: [Batch Variate Time]

        if x.size(-1) != self.seq_len:
            raise ValueError(
                f"Expected {self.seq_len} history steps, got {x.size(-1)}"
            )

        if x_mark is not None:
            xm = x_mark.transpose(1, 2)
            if xm.size(-1) != x.size(-1):
                raise ValueError(
                    f"Calendar history has {xm.size(-1)} steps, expected {x.size(-1)}"
                )
            x = torch.cat([x, xm], 1)

        x = self.value_embedding(x)
        # x: [Batch Variate d_model]

        return self.dropout(x)
