import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLM(nn.Module):
    def __init__(self, latent_dim, in_channels):
        super(FiLM, self).__init__()
        self.scale = nn.Sequential(
            nn.Linear(latent_dim, in_channels),
            nn.SiLU()
        )
        self.bias = nn.Sequential(
            nn.Linear(latent_dim, in_channels),
            nn.SiLU()
        )

    def forward(self, x, dependency):
        batch_size, feature_dim, hidden_dim = x.shape  # (batch_size, feature_dim, hidden_dim)
        dependency = dependency.clone()
        
        if dependency.dim() == 3:
            dependency = dependency.mean(dim=1)  # (batch_size, latent_dim)
        elif dependency.dim() == 2:
            dependency = dependency.squeeze(1)  
            dependency = dependency.unsqueeze(0)  
            dependency = dependency.expand(x.shape[0], -1)

        expected_dim = self.scale[0].in_features  # 128 (latent_dim)

        if dependency.shape[-1] != expected_dim:
            dependency = dependency[..., :expected_dim]  
            dependency = F.pad(dependency, (0, expected_dim - dependency.shape[-1]), "constant", 0)  

        scale = self.scale(dependency)  # (batch_size, in_channels)
        bias = self.bias(dependency)  # (batch_size, in_channels)

        if scale.dim() == 2:
            scale = scale.unsqueeze(1).expand(-1, x.shape[1], -1)
        if bias.dim() == 2:
            bias = bias.unsqueeze(1).expand(-1, x.shape[1], -1)

        return x * scale + bias
