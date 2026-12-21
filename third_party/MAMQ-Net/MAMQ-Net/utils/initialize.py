import torch
import torch.nn as nn
import torch.nn.init as init

def weights_init(net, init_type="normal", init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        

        if hasattr(m, "weight") and classname.find("Conv") != -1:
            if init_type == "normal":
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == "xavier":
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == "kaiming":
                init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            elif init_type == "orthogonal":
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError(
                    "initialization method [%s] is not implemented" % init_type
                )
                

        elif classname.find("BatchNorm2d") != -1:
            init.normal_(m.weight.data, 1.0, 0.02)
            init.constant_(m.bias.data, 0.0)
            

        elif classname.find("LayerNorm") != -1:  
            init.normal_(m.weight.data, 1.0, 0.02)
            init.constant_(m.bias.data, 0.0)
            

        elif classname.find("Linear") != -1:
            if hasattr(m, "weight") and m.weight is not None:
                if init_type == "normal":
                    init.normal_(m.weight.data, 0.0, init_gain)
                elif init_type == "xavier":
                    init.xavier_normal_(m.weight.data, gain=init_gain)
                elif init_type == "kaiming":
                    init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
                elif init_type == "orthogonal":
                    init.orthogonal_(m.weight.data, gain=init_gain)
            
            if hasattr(m, "bias") and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
                

        elif classname == "MultiheadAttention":
            embed_dim = m.embed_dim
            

            if m.in_proj_weight is not None:

                q_weight = m.in_proj_weight[:embed_dim]
                k_weight = m.in_proj_weight[embed_dim:2*embed_dim]
                v_weight = m.in_proj_weight[2*embed_dim:]
                
                if init_type == "normal":
                    init.normal_(q_weight, 0.0, init_gain)
                    init.normal_(k_weight, 0.0, init_gain)
                    init.normal_(v_weight, 0.0, init_gain)
                elif init_type == "xavier":
                    init.xavier_normal_(q_weight, gain=init_gain)
                    init.xavier_normal_(k_weight, gain=init_gain)
                    init.xavier_normal_(v_weight, gain=init_gain)
                elif init_type == "kaiming":
                    init.kaiming_normal_(q_weight, a=0, mode="fan_in")
                    init.kaiming_normal_(k_weight, a=0, mode="fan_in")
                    init.kaiming_normal_(v_weight, a=0, mode="fan_in")
                elif init_type == "orthogonal":
                    init.orthogonal_(q_weight, gain=init_gain)
                    init.orthogonal_(k_weight, gain=init_gain)
                    init.orthogonal_(v_weight, gain=init_gain)
            

            if m.in_proj_bias is not None:
                init.constant_(m.in_proj_bias, 0.0)
            

            if hasattr(m.out_proj, "weight") and m.out_proj.weight is not None:
                if init_type == "normal":
                    init.normal_(m.out_proj.weight.data, 0.0, init_gain)
                elif init_type == "xavier":
                    init.xavier_normal_(m.out_proj.weight.data, gain=init_gain)
                elif init_type == "kaiming":
                    init.kaiming_normal_(m.out_proj.weight.data, a=0, mode="fan_in")
                elif init_type == "orthogonal":
                    init.orthogonal_(m.out_proj.weight.data, gain=init_gain)
            
            if hasattr(m.out_proj, "bias") and m.out_proj.bias is not None:
                init.constant_(m.out_proj.bias.data, 0.0)

    net.apply(init_func)
    print("initialize network with %s" % init_type)