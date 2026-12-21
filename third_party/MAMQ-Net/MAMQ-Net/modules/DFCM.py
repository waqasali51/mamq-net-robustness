import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange
    
class GCM1(nn.Module):
    def __init__(self, c_in, c_out, k_size=3, stride=1, padding=1):
        super(GCM1, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.dw = nn.Conv2d(c_in, c_in, k_size, stride, padding, groups=c_in)
        self.pw = nn.Conv2d(c_in, c_out, 1, 1)

    def forward(self, x):
        out = self.dw(x)
        out = self.pw(out)
        return out


class GCM2(nn.Module):
    def __init__(self, c_in, c_out, k_size=3, stride=1, padding=1):
        super(GCM2, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.dw = nn.Conv2d(c_out, c_out, k_size, stride, padding, groups=c_out)
        self.pw = nn.Conv2d(c_in, c_out, 1, 1)

    def forward(self, x):
        out = self.dw(x)
        out = self.pw(out)

        return out


class DFCM(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.fa = nn.Conv2d(dim1, dim2, 1)
        self.fr0 = nn.AdaptiveAvgPool2d(1)
        self.fr1 = nn.Linear(dim2, dim2)
        self.fr2 = nn.Linear(dim2, dim2)

        self.qx = GCM1(dim2, dim2)
        self.kx = GCM1(dim2, dim2)
        self.vx = GCM1(dim2, dim2)
        self.projx = GCM2(dim2, dim2)

        self.qy = GCM1(dim2, dim2)
        self.ky = GCM1(dim2, dim2)
        self.vy = GCM1(dim2, dim2)
        self.projy = GCM2(dim2, dim2)

    def forward(self, x, y):

        residual_x = x
        residual_y = y


        b_x, c_x, h_x, w_x = x.shape


        y_seq = rearrange(y, 'b c h w -> b (h w) c')
        b_y, n_y, c_y = y_seq.shape
        h_y = w_y = int(n_y ** 0.5)


        x_feat = self.fa(x)
        y_feat = y_seq.reshape(b_y, h_y, w_y, c_y).permute(0, 3, 1, 2)  # BCHW

  
        avg_x = self.fr0(x_feat).permute(0, 2, 3, 1)
        avg_y = self.fr0(y_feat).permute(0, 2, 3, 1)
        weight_x = self.fr1(avg_x)
        weight_y = self.fr2(avg_y)


        x_feat = x_feat.permute(0, 2, 3, 1) * weight_x
        y_feat = y_feat.permute(0, 2, 3, 1) * weight_y

        x_feat = x_feat.permute(0, 3, 1, 2)
        y_feat = y_feat.permute(0, 3, 1, 2)


        q_y = self.qy(y_feat).reshape(
            b_y, 8, c_y // 8, h_y // 4, 4, w_y // 4, 4
        ).permute(0, 3, 5, 1, 4, 6, 2).reshape(b_y, n_y // 16, 8, 16, c_y // 8)

        k_x = self.kx(x_feat).reshape(
            b_y, 8, c_y // 8, h_y // 4, 4, w_y // 4, 4
        ).permute(0, 3, 5, 1, 4, 6, 2).reshape(b_y, n_y // 16, 8, 16, c_y // 8)

        v_x = self.vx(x_feat).reshape(
            b_y, 8, c_y // 8, h_y // 4, 4, w_y // 4, 4
        ).permute(0, 3, 5, 1, 4, 6, 2).reshape(b_y, n_y // 16, 8, 16, c_y // 8)

        attn_x = (q_y @ k_x.transpose(-2, -1)) * (c_y ** -0.5)
        attn_x = attn_x.softmax(dim=-1)
        attn_x = (attn_x @ v_x).transpose(2, 3).reshape(
            b_y, h_y // 4, w_x // 4, 4, 4, c_y
        )
        attn_x = attn_x.transpose(2, 3).reshape(
            b_y, h_y, w_y, c_y
        ).permute(0, 3, 1, 2)
        attn_x = self.projx(attn_x)


        q_x = self.qx(x_feat).reshape(
            b_y, 8, c_y // 8, h_y // 4, 4, w_y // 4, 4
        ).permute(0, 3, 5, 1, 4, 6, 2).reshape(b_y, n_y // 16, 8, 16, c_y // 8)

        k_y = self.ky(y_feat).reshape(
            b_y, 8, c_y // 8, h_y // 4, 4, w_y // 4, 4
        ).permute(0, 3, 5, 1, 4, 6, 2).reshape(b_y, n_y // 16, 8, 16, c_y // 8)

        v_y = self.vy(y_feat).reshape(
            b_y, 8, c_y // 8, h_y // 4, 4, w_y // 4, 4
        ).permute(0, 3, 5, 1, 4, 6, 2).reshape(b_y, n_y // 16, 8, 16, c_y // 8)

        attn_y = (q_x @ k_y.transpose(-2, -1)) * (c_y ** -0.5)
        attn_y = attn_y.softmax(dim=-1)
        attn_y = (attn_y @ v_y).transpose(2, 3).reshape(
            b_y, h_y // 4, w_x // 4, 4, 4, c_y
        )
        attn_y = attn_y.transpose(2, 3).reshape(
            b_y, h_y, w_y, c_y
        ).permute(0, 3, 1, 2)
        attn_y = self.projy(attn_y)


        out_x = attn_x + residual_x
        out_y = attn_y + residual_y

        return out_x, out_y