# model/reverse_diffusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import FiLM

class ReverseDiffusionUNet(nn.Module):
    def __init__(self, latent_dim, target_dim, time_embed_dim=128, nhead=4, num_layers=3):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_embed_dim), nn.SiLU(), nn.Linear(time_embed_dim, time_embed_dim)
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim + time_embed_dim, nhead=nhead,
            dim_feedforward=512, dropout=0.1, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # dependency is always interpolated to latent_dim channels by
        # align_tensor() before it reaches this module (see
        # DiffusionModel_Gaussian.p_sample), so the projection's input size
        # is known at construction time. Creating it eagerly here - instead
        # of lazily on first forward() - matters: train.py builds its
        # optimizer over model.parameters() right after construction and
        # before any forward pass, so a layer created lazily inside
        # forward() is never in the optimizer's parameter list and never
        # receives a gradient update, silently staying at its random init
        # for the entire training run.
        self._dep_in_dim = latent_dim
        self.dependency_proj = nn.Linear(latent_dim, latent_dim)
        self.film = FiLM(latent_dim=latent_dim, in_channels=latent_dim + time_embed_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + time_embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, target_dim)
        )

        # Retained for inspection; not used in forward().
        self.intermediate_features = None

    def _check_dep_proj(self, dep: torch.Tensor):
        # Deliberately NOT auto-recreating dependency_proj on a shape
        # mismatch anymore: doing so would silently replace the trained
        # (optimizer-tracked) layer with a fresh random one mid-training,
        # exactly the failure mode this module used to have. A mismatch
        # here means align_tensor()'s output size changed unexpectedly
        # upstream and should be fixed there, not papered over here.
        in_dim = dep.size(-1)
        if in_dim != self._dep_in_dim:
            raise RuntimeError(
                f"dependency_proj expects input dim {self._dep_in_dim} but got {in_dim}; "
                "check that align_tensor(dependency, x_t) still produces latent_dim-wide output."
            )

    def forward(self, x, dependency, t=None):
        """
        x: (B, N, latent_dim + time_dim); time_dim is concatenated here.
        dependency: (B, N, *), (B, *) or (B, 1, *); all are accepted.
        """
        B, N, C = x.shape
        if t is not None:
            t = t.to(x.device)
            t_embed = self.time_mlp(t.float().unsqueeze(-1))    # (B,time_dim)
            t_embed = t_embed.unsqueeze(1).expand(-1, N, -1)    # (B,N,time_dim)
            x = torch.cat([x, t_embed], dim=-1)                 # (B,N,C+time_dim)

        x = x.transpose(0, 1)
        x = self.encoder(x)
        x = x.transpose(0, 1)
        self.intermediate_features = x.detach().cpu()

        # Normalise dependency to (B, N, *).
        if dependency is None:
            dep = torch.zeros(B, N, 1, device=x.device)
        else:
            dep = dependency
            while dep.dim() < 3: dep = dep.unsqueeze(1)
            if dep.size(1) != N: dep = dep.expand(B, N, dep.size(-1))

        self._check_dep_proj(dep)
        dep_proj = self.dependency_proj(dep.float())            # (B,N,latent_dim)

        x = self.film(x, dep_proj)                              # (B,N,latent_dim + time_dim)
        out = self.decoder(x)                                   # (B,N,target_dim)
        return out
