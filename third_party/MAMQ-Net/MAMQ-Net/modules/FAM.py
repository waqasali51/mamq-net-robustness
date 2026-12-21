import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x
    
    

class FeatureAlignmentModule(nn.Module):
    def __init__(self, c_in, c_out):

        super().__init__()
        self.route1 = nn.Sequential(
            nn.Conv2d(c_in, c_out, 1),
            nn.BatchNorm2d(c_out)  
        )
        self.route2 = nn.Sequential(
            nn.Conv2d(c_out, c_in, 1),
            LayerNorm2d(c_in)  
        )
    def TtoC(self,x):
        return self.route1(x)
    def CtoT(self,x):
        return self.route2(x)