import torch, torch.nn as nn
import torch.nn.functional as F
from modules.backbone.segformer import mit_b3
from modules.backbone.convnext import convnext_base
from modules.DFCM import DFCM
from modules.MFAM import MFAM
from modules.FAM import FeatureAlignmentModule
from modules.FAM import LayerNorm2d
from modules.ESM import ESM
from utils.initialize import weights_init
from IMDLBenCo.registry import MODELS
from modules.MNFM import MNFM
from modules.QMFD import QMFD

    
@MODELS.register_module()
class MAMQ(nn.Module):
    def __init__(self, input_size=512, number_heads= [4,8,8,16], num_queries=16, embed_dim=64, rbk_path="./pretrained/mit_b3.pth", nbk_path="./pretrained/mit_b3.pth"):
        super().__init__()
        self.rbk_path = rbk_path
        self.nbk_path = nbk_path
        self.gae= mit_b3()
        self.lae= mit_b3()
        self.input_size=input_size
        self.fcfm1 = DFCM(64, 64)
        self.fcfm2 = DFCM(128, 128)
        self.fcfm3 = DFCM(320, 320)
        self.fcfm4 = DFCM(512, 512)
        self.mfam1 = MFAM(64, number_heads[0])
        self.mfam2 = MFAM(128, number_heads[1])
        self.mfam3 = MFAM(320, number_heads[2])
        self.mfam4 = MFAM(512, number_heads[3])
        self.query = nn.Parameter(torch.ones((num_queries, embed_dim))*1e-6)
        

        self.mlp1 = nn.Sequential(
            nn.Linear(64,128),
            nn.LayerNorm(128),
            nn.GELU()
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(128,320),
            nn.LayerNorm(320),
            nn.GELU()
        )
        self.mlp3 = nn.Sequential(
            nn.Linear(320,512),
            nn.LayerNorm(512),
            nn.GELU()
        )
        self.ESM = ESM([64,128,320,512])

        self.qmfd = QMFD()

        
        weights_init(self)
        self.load_weight()
        self.mnfm = MNFM(modals=['noiseprint','bayar', 'srm'], noiseprint_path="./pretrained/np++.pth")
        self.dice_loss = self._dice_loss
        
        
    def load_weight(self):
        if self.rbk_path is not None:
            checkpoint = torch.load(self.rbk_path)
            if "state_dict" in checkpoint:
                self.gae.load_state_dict(
                    checkpoint["state_dict"], strict=False
                )
            else:
                self.gae.load_state_dict(checkpoint, strict=False)
               
            print("Loading gae is successful")
        
        if self.nbk_path is not None:
            checkpoint = torch.load(self.nbk_path)
            if "state_dict" in checkpoint:
                self.lae.load_state_dict(
                    checkpoint["state_dict"], strict=False
                )
            else:
                self.lae.load_state_dict(checkpoint, strict=False)
               
            print("Loading lae is successful")

    @staticmethod
    def _dice_loss(out, gt, smooth=1.0):
        gt = gt.view(-1)
        out = out.view(-1)
        intersection = (gt * out).sum()
        dice = (2.0 * intersection + smooth) / (
            torch.square(gt).sum() + torch.square(out).sum() + smooth
        )
        return 1.0 - dice
    


        
    
    

    def forward(self, image, mask=None, edge_mask=None, *args, **kwargs):
        B,C,H,W=image.shape
        query = self.query.unsqueeze(0).expand(B, -1, -1)
        f_noise = self.mnfm(image)
        r = []
        q = []
        n = []
        
        # # stage 1
        f_rgb1 = self.gae.stage1(image)
        f_noise1 = self.lae.stage1(f_noise)
        f_rgb1,f_noise1 = self.fcfm1(f_rgb1,f_noise1)
        r.append(f_rgb1)
        query = self.mfam1(query, f_rgb1, f_noise1)
        q.append(query)
        n.append(f_noise1)

        # # stage 2
        query = self.mlp1(query)
        f_rgb2 = self.gae.stage2(f_rgb1)
        f_noise2 = self.lae.stage2(f_noise1)
        f_rgb2,f_noise2 = self.fcfm2(f_rgb2,f_noise2)
        r.append(f_rgb2)
        query = self.mfam2(query, f_rgb2, f_noise2)
        q.append(query)
        n.append(f_noise2)

 
        
        # # stage 3
        query = self.mlp2(query)
        f_rgb3 = self.gae.stage3(f_rgb2)
        f_noise3 = self.lae.stage3(f_noise2)
        f_rgb3,f_noise3 = self.fcfm3(f_rgb3,f_noise3)
        r.append(f_rgb3)
        query = self.mfam3(query, f_rgb3, f_noise3)
        q.append(query)
        n.append(f_noise3)

        
        # # stage 4
        query = self.mlp3(query)
        f_rgb4 = self.gae.stage4(f_rgb3)
        f_noise4 = self.lae.stage4(f_noise3)
        f_rgb4,f_noise4 = self.fcfm4(f_rgb4,f_noise4)
        r.append(f_rgb4)
        query = self.mfam4(query, f_rgb4, f_noise4)
        q.append(query)
        n.append(f_noise4)
        
        res1 = self.ESM(r)
        edge_output = F.interpolate(res1, size=(H,W), mode="bilinear", align_corners=True)
        edge_output = torch.sigmoid(edge_output)
        mask_output = self.qmfd(r,q,n)
        output = F.interpolate(mask_output, size=(H,W), mode="bilinear", align_corners=False)
        output = torch.sigmoid(output)
        edge_loss = self.dice_loss(edge_output,edge_mask)
        seg_loss = self.dice_loss(output,mask)
        loss = 0.2*seg_loss+0.8*edge_loss
        
        output_dict = {
            # loss for backward
            "backward_loss": loss,
            # predicted mask, will calculate for metrics automatically
            "pred_mask": output,
            # predicted binaray label, will calculate for metrics automatically
            "pred_label": None,

            # ----values below is for visualization----
            # automatically visualize with the key-value pairs
            "visual_loss": {
                # keys here can be customized by yourself.
                "predict_loss": loss

            },

            "visual_image": {
                # keys here can be customized by yourself.
                "pred_mask": output,
            }
            # -------------------------------------------------------------
        }
        

        
        return output_dict
        
        
        
        
        
        
    
    