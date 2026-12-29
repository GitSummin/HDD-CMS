# model/gnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphNeuralNetwork(nn.Module):
    def __init__(self, N_fingerprints, dim, layer_hidden, layer_output, device, feature_dim=9):
        super().__init__()
        self.device = device
        self.dim = dim

        self.embed_fingerprint = nn.Embedding(N_fingerprints, dim)
        self.W_fingerprint = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layer_hidden)])
        self.attn_fc = nn.Linear(dim, 1)          # pooling weights
        self.feature_fc = nn.Linear(feature_dim, dim)
        self.fusion_proj = nn.Linear(dim * 2, dim)

        for w in self.W_fingerprint:
            nn.init.xavier_uniform_(w.weight); nn.init.zeros_(w.bias)
        nn.init.xavier_uniform_(self.feature_fc.weight); nn.init.zeros_(self.feature_fc.bias)
        nn.init.xavier_uniform_(self.fusion_proj.weight); nn.init.zeros_(self.fusion_proj.bias)


    def update(self, adjacency, vectors, layer, _dependency_ignored=None):
        # Graph-attention update, masked to actual bonded neighbors (+ self
        # loop) via `adjacency`. Previously `adjacency` was accepted as a
        # parameter but never referenced in this body - the attention was
        # full, unmasked self-attention over every atom pair regardless of
        # molecular connectivity, i.e. this "GNN" was blind to bonding
        # structure entirely and only saw atoms as an unordered set of
        # radius-1 fingerprint tokens, which makes structurally unrelated
        # molecules collapse onto near-identical pooled embeddings. Masking
        # restores real message passing along bonds.
        h = self.W_fingerprint[layer](vectors)     # (B,N,D) or (N,D)
        if h.dim() == 2:
            N = h.size(0)
            mask = (adjacency + torch.eye(N, device=h.device)) > 0
            scores = h @ h.t()                     # (N,N)
            scores = scores.masked_fill(~mask, float('-inf'))
            attn = F.softmax(scores, dim=-1)
            out = attn @ h                         # (N,D)
        else:
            B, N, _ = h.shape
            adj3 = adjacency if adjacency.dim() == 3 else adjacency.unsqueeze(0)
            mask = (adj3 + torch.eye(N, device=h.device).unsqueeze(0)) > 0
            scores = torch.matmul(h, h.transpose(1, 2))  # (B,N,N)
            scores = scores.masked_fill(~mask, float('-inf'))
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, h)                                   # (B,N,D)
        return F.relu(out)


    def _ensure_3d(self, x):
        return (x.unsqueeze(0), True) if x.dim()==2 else (x, False)


    def gnn(self, fingerprints, adjacencies, molecular_sizes, _dependency_ignored=None):
        fps = torch.clamp(fingerprints, 0, self.embed_fingerprint.num_embeddings-1)
        x = self.embed_fingerprint(fps)             # (B,N,D) or (N,D)
        x3, was_2d = self._ensure_3d(x)
        for l in range(len(self.W_fingerprint)):
            # Residual/skip connection: each layer used to fully REPLACE
            # x3 rather than accumulate onto it, so 6 rounds of
            # aggregation + L2-normalization drove every atom in a
            # molecule to converge on an (almost) identical vector -
            # classic GNN oversmoothing. For small molecules the
            # within-molecule atom-atom cosine similarity reaches 1.0 after
            # all layers, leaving pooling no per-atom signal to work with.
            # Carrying the previous layer's representation forward lets
            # early, less-smoothed distinguishing information survive
            # alongside each layer's new aggregated signal.
            x3 = F.normalize(x3 + self.update(adjacencies, x3, l, None), p=2, dim=-1)
        return x3.squeeze(0) if was_2d else x3      # node-wise


    def pool_global(self, node_vectors):
        """node_vectors: (B,N,D) or (N,D) -> (B,D) or (D,) attention pooling"""
        x3, was_2d = self._ensure_3d(node_vectors)          # (B,N,D)
        w = torch.softmax(self.attn_fc(x3).squeeze(-1),  dim=1)  # (B,N)
        g = torch.sum(x3 * w.unsqueeze(-1), dim=1)               # (B,D)
        return g.squeeze(0) if was_2d else g


    def forward(self, fingerprints, adjacencies, molecular_sizes, dependency_ignored, feature_tensor):
        node_vectors = self.gnn(fingerprints, adjacencies, molecular_sizes, None)  # (B,N,D) or (N,D)

        if feature_tensor is None:
            merged = torch.cat([node_vectors, node_vectors], dim=-1)
            return self.fusion_proj(merged)

        feat = self.feature_fc(feature_tensor)                       # (B,D) or (D,)
        node3, was_2d = self._ensure_3d(node_vectors)
        if feat.dim()==1: feat = feat.unsqueeze(0)                   # (1,D)
        if feat.size(0)!=node3.size(0): feat = feat.expand(node3.size(0), feat.size(-1))
        feat3 = feat.unsqueeze(1).expand(node3.size(0), node3.size(1), feat.size(-1))  # (B,N,D)
        out = self.fusion_proj(torch.cat([node3, feat3], dim=-1))    # (B,N,D)
        return out.squeeze(0) if was_2d else out
