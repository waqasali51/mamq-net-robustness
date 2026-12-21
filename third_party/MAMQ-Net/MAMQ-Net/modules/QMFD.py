import torch
import torch.nn as nn
import torch.nn.functional as F

class QMFD(nn.Module):
    def __init__(self):
        super(QMFD, self).__init__()
        self.fusion1 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 2, 2),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        self.fusion2 = nn.Sequential(
            nn.Conv2d(256, 128, 3, 1, 2, 2),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        self.fusion3 = nn.Sequential(
            nn.Conv2d(640, 320, 3, 1, 2, 2),
            nn.BatchNorm2d(320),
            nn.GELU()
        )
        self.fusion4 = nn.Sequential(
            nn.Conv2d(1024, 512, 3, 1, 2, 2),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        self.linear_pred = nn.Conv2d(64, 1, kernel_size=3, padding=1)

    def forward(self, r, q, n):
        f_rgb1, f_rgb2, f_rgb3, f_rgb4 = r
        query1, query2, query3, query4 = q
        f_noise1, f_noise2, f_noise3, f_noise4 = n

        # ---------- scale 1 ----------
        f_1 = self.fusion1(torch.cat([f_rgb1, f_noise1], dim=1))
        query_tmp = query1.unsqueeze(-1).unsqueeze(-1)
        f_1 = f_1.unsqueeze(1)
        f_1 = (query_tmp * f_1).sum(dim=2)

        # ---------- scale 2 ----------
        f_2 = self.fusion2(torch.cat([f_rgb2, f_noise2], dim=1))
        query_tmp = query2.unsqueeze(-1).unsqueeze(-1)
        f_2 = f_2.unsqueeze(1)
        f_2 = (query_tmp * f_2).sum(dim=2)

        # ---------- scale 3 ----------
        f_3 = self.fusion3(torch.cat([f_rgb3, f_noise3], dim=1))
        query_tmp = query3.unsqueeze(-1).unsqueeze(-1)
        f_3 = f_3.unsqueeze(1)
        f_3 = (query_tmp * f_3).sum(dim=2)

        # ---------- scale 4 ----------
        f_4 = torch.cat([f_rgb4, f_noise4], dim=1)
        f_4 = self.fusion4(f_4)
        query_tmp = query4.unsqueeze(-1).unsqueeze(-1)
        f_4 = f_4.unsqueeze(1)
        f_4 = (query_tmp * f_4).sum(dim=2)

        b,c,h,w = f_1.shape
        f_2 = F.interpolate(f_2, size=(h,w), mode="bilinear", align_corners=True)
        f_3 = F.interpolate(f_3, size=(h,w), mode="bilinear", align_corners=True)
        f_4 = F.interpolate(f_4, size=(h,w), mode="bilinear", align_corners=True)

        # ---------- mask head ----------
        f_mask = torch.cat([f_1, f_2, f_3, f_4], dim=1)
        mask_output = self.linear_pred(f_mask)

        return mask_output