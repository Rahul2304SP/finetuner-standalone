"""Qwen 4's n-gram table (the PLE module, about 20 billion numbers, 41 GB at 16 bits) stays in the memory-mapped model files.

MappedTable stands where the model had ple.ple_embedding.ngram_embedding (an nn.Embedding). The model's own code sends the row ids to
`weight.device` and moves what comes back to the card, so: weight is a CPU tensor, the lookup runs on the CPU, and only the rows the batch
names are read from disk and copied to the card. The rows are frozen (no gradient, never written). The tensors are plain attributes, not
parameters or buffers, so model.to(card), the Trainer and save_pretrained never see the table.
"""
import torch


class MappedTable(torch.nn.Module):
    def __init__(self, parts, compute_dtype, stats):
        super().__init__()
        self.parts = list(parts)  # CPU tensors [rows_i, dim], in row order
        starts = [0]
        for p in self.parts:
            starts.append(starts[-1] + p.shape[0])
        self.starts = torch.tensor(starts, dtype=torch.long)
        self.num_embeddings, self.embedding_dim = starts[-1], self.parts[0].shape[1]
        self.compute_dtype = compute_dtype
        self.stats = stats
        stats.setdefault("table_calls", 0)
        stats.setdefault("table_rows", 0)

    @property
    def weight(self):
        return self.parts[0]

    def forward(self, ids):
        flat = ids.detach().to("cpu").reshape(-1).long()
        wanted, back = torch.unique(flat, return_inverse=True)  # sorted: each file is read front to back, each row once
        if wanted.numel() and (int(wanted[0]) < 0 or int(wanted[-1]) >= self.num_embeddings):
            raise IndexError("an n-gram row id is outside the table")
        rows = torch.empty((wanted.numel(), self.embedding_dim), dtype=self.parts[0].dtype)
        which = torch.bucketize(wanted, self.starts, right=True) - 1
        for i in torch.unique(which).tolist():
            here = which == i
            rows[here] = self.parts[i][wanted[here] - self.starts[i]]
        self.stats["table_calls"] += 1
        self.stats["table_rows"] += int(wanted.numel())
        return rows.to(self.compute_dtype)[back].reshape(*ids.shape, self.embedding_dim)
