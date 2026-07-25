import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.optim import lr_scheduler
from torchvision import models


###############################################################################
# Helper Functions
###############################################################################

class Identity(nn.Module):
    def forward(self, x):
        return x

def get_norm_layer(norm_type="instance"):

    if norm_type == "batch":
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == "instance":
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == "none":
        norm_layer = lambda x: Identity()
    else:
        raise NotImplementedError("normalization layer [%s] is not found" % norm_type)
    return norm_layer


def get_scheduler(optimizer, opt):

    if opt.lr_policy == "linear":
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + opt.epoch_count - opt.niter) / float(opt.niter_decay + 1)
            return lr_l

        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == "step":
        scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == "plateau":
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == "cosine":
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.niter, eta_min=0)
    else:
        return NotImplementedError("learning rate policy [%s] is not implemented" % opt.lr_policy)
    return scheduler


def init_weights(net, init_type="normal", init_gain=0.02):


    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and (classname.find("Conv") != -1 or classname.find("Linear") != -1):
            if init_type == "normal":
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == "xavier":
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == "kaiming":
                init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            elif init_type == "orthogonal":
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError("initialization method [%s] is not implemented" % init_type)
            if hasattr(m, "bias") and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find("BatchNorm2d") != -1:
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print("initialize network with %s" % init_type)
    net.apply(init_func)


def init_net(net, init_type="normal", init_gain=0.02, gpu_ids=[]):

    if len(gpu_ids) > 0:
        assert torch.cuda.is_available()
        net.to(gpu_ids[0])
        net = torch.nn.DataParallel(net, gpu_ids)
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_G(input_nc, output_nc, ngf, netG, norm="batch", use_dropout=False, init_type="normal", init_gain=0.02,
             gpu_ids=[]):

    net = None
    norm_layer = get_norm_layer(norm_type=norm)
    if netG == "UnetFusion":
        net = UnetFusion(input_nc, output_nc, ngf)
    else:
        raise NotImplementedError("Generator model name [%s] is not recognized" % netG)
    return init_net(net, init_type, init_gain, gpu_ids)


##############################################################################
# Classes: BAGM & SCMM & BRIC_Net
##############################################################################

import torch
import torch.nn as nn

class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)



class SCMM_module(nn.Module):
    """
    Spatial-Channel Mutual Modulation
    """
    def __init__(self, channels):
        super(SCMM_module, self).__init__()
        mid_channels = channels // 4

        # Spatial
        self.spatial_gate_rgb = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.Conv2d(channels, mid_channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.spatial_gate_struct = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.Conv2d(channels, mid_channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # Channel
        self.channel_gate_rgb = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.channel_gate_struct = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.fuse_block = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels)
        )
        self.final_act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, f_color, f_struct):
        identity_color = f_color
        s_weight_struct = self.spatial_gate_struct(f_struct)
        s_weight_color = self.spatial_gate_rgb(f_color)
        c_weight_struct = self.channel_gate_struct(f_struct)
        c_weight_color = self.channel_gate_rgb(f_color)

        f_color_interacted = f_color * s_weight_struct * c_weight_struct
        f_struct_interacted = f_struct * s_weight_color * c_weight_color

        f_fused = torch.cat([f_color_interacted, f_struct_interacted], dim=1)
        f_fused = self.fuse_block(f_fused)
        return self.final_act(f_fused + identity_color)


class SqueezeAndExcitation(nn.Module):
    def __init__(self, channel, reduction=16, activation=nn.ReLU(inplace=True)):
        super(SqueezeAndExcitation, self).__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, kernel_size=1),
            activation,
            nn.Conv2d(channel // reduction, channel, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weighting = F.adaptive_avg_pool2d(x, 1)
        weighting = self.fc(weighting)
        return x * weighting


class BAGM_module(nn.Module):
    """
    Boundary-Adaptive Gated Mixing
    """
    def __init__(self, channels_in, activation=nn.ReLU(inplace=True), num_heads=8):
        super(BAGM_module, self).__init__()
        self.num_heads = num_heads
        self.se_rgb = SqueezeAndExcitation(channels_in, activation=activation)
        self.se_depth = SqueezeAndExcitation(channels_in, activation=activation)

        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels_in * 2, channels_in // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels_in // 2),
            activation,
            nn.Conv2d(channels_in // 2, num_heads, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, rgb, depth):
        rgb_se = self.se_rgb(rgb)
        depth_se = self.se_depth(depth)
        cat_feat = torch.cat([rgb_se, depth_se], dim=1)
        multi_masks = self.gate_conv(cat_feat)

        B, C, H, W = rgb_se.shape
        group_dim = C // self.num_heads
        rgb_groups = rgb_se.view(B, self.num_heads, group_dim, H, W)
        depth_groups = depth_se.view(B, self.num_heads, group_dim, H, W)
        mask_groups = multi_masks.unsqueeze(2)

        out_groups = rgb_groups * mask_groups + depth_groups * (1 - mask_groups)
        return out_groups.view(B, C, H, W)


# Encoder/Decoder

class EncoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x): return self.model(x)

class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 2, 2, 0, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x): return self.model(x)

class SCMM_Encoder_Block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.encoder = EncoderBlock(in_c, out_c)
        self.scmm = SCMM_module(out_c)

    def forward(self, x_rgb, x_l_processed):
        r_feat = self.encoder(x_rgb)
        r_fused = self.scmm(r_feat, x_l_processed)
        return r_fused

class SCMM_Decoder_Block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.scmm = SCMM_module(in_c)
        self.decoder = DecoderBlock(in_c, out_c)

    def forward(self, x_rgb, x_l_fused):
        fused = self.scmm(x_rgb, x_l_fused)
        return self.decoder(fused)


class L_Bottleneck(nn.Module):
    def __init__(self, in_c, mid_c):
        super().__init__()
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_c, mid_c, 4, 2, 1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.expand_conv = nn.Sequential(
            nn.ConvTranspose2d(mid_c, in_c, 2, 2, 0, bias=False),
            nn.BatchNorm2d(in_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, l4):
        b_l = self.reduce_conv(l4)
        up_64_l = self.expand_conv(b_l)
        return up_64_l, b_l


class R_Bottleneck(nn.Module):
    def __init__(self, in_c, mid_c):
        super().__init__()
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_c, mid_c, 4, 2, 1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.scmm = SCMM_module(mid_c)
        self.expand_conv = nn.Sequential(
            nn.ConvTranspose2d(mid_c, in_c, 2, 2, 0, bias=False),
            nn.BatchNorm2d(in_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, r4_f, b_l):
        b_r = self.reduce_conv(r4_f)
        b_f = self.scmm(b_r, b_l)
        up_64_r = self.expand_conv(b_f)
        return up_64_r


class UnetFusion(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=64):
        super(UnetFusion, self).__init__()

        self.rgb_proj1 = nn.Conv2d(4, ngf, 3, 1, 1)
        self.l_proj1 = nn.Conv2d(2, ngf, 3, 1, 1)

        # Encoder: 1->2->3(SCMM)
        self.rgb_enc1 = EncoderBlock(ngf, ngf * 2)
        self.l_enc1 = EncoderBlock(ngf, ngf * 2)

        self.rgb_enc2 = EncoderBlock(ngf * 2, ngf * 4)
        self.l_enc2 = EncoderBlock(ngf * 2, ngf * 4)

        self.l_enc3 = EncoderBlock(ngf * 4, ngf * 8)
        self.scmm_enc3 = SCMM_Encoder_Block(ngf * 4, ngf * 8)

        # Bottleneck
        self.bottle_l = L_Bottleneck(ngf * 8, ngf * 16)
        self.bottle_r = R_Bottleneck(ngf * 8, ngf * 16)

        # Decoder: 1(SCMM)->2->3
        self.scmm_dec1 = SCMM_Decoder_Block(ngf * 8, ngf * 4)

        self.rgb_dec2 = DecoderBlock(ngf * 4, ngf * 2)
        self.rgb_dec3 = DecoderBlock(ngf * 2, ngf)

        self.l_dec1 = DecoderBlock(ngf * 8, ngf * 4)
        self.l_dec2 = DecoderBlock(ngf * 4, ngf * 2)
        self.l_dec3 = DecoderBlock(ngf * 2, ngf)

        # BAGM
        self.bagm1 = BAGM_module(ngf * 2)
        self.bagm2 = BAGM_module(ngf * 4)
        self.bagm3 = BAGM_module(ngf * 4)
        self.bagm4 = BAGM_module(ngf * 2)

        self.l_dec_fuse3 = nn.Conv2d(ngf * 16, ngf * 8, 3, 1, 1)
        self.l_dec_fuse2 = nn.Conv2d(ngf * 8, ngf * 4, 3, 1, 1)
        self.l_dec_fuse1 = nn.Conv2d(ngf * 4, ngf * 2, 3, 1, 1)

        self.rgb_reduce3 = nn.Conv2d(ngf * 8, ngf * 4, 3, 1, 1)
        self.rgb_reduce2 = nn.Conv2d(ngf * 4, ngf * 2, 3, 1, 1)

        self.rgb_proj2 = nn.Conv2d(ngf * 2, output_nc, 3, 1, 1)
        self.l_proj2 = nn.Conv2d(ngf * 2, 1, 3, 1, 1)
        self.tanh = nn.Tanh()

    def forward(self, x, x_hmc, x_mask, x_edge):
        # --- Encoder Path ---
        r1 = self.rgb_proj1(torch.cat([x, x_mask], dim=1))
        l1 = self.l_proj1(torch.cat([x_hmc, x_edge], dim=1))

        r2 = self.rgb_enc1(r1)
        l2 = self.l_enc1(l1)
        enc_fa2 = self.bagm1(r2, l2)

        r3 = self.rgb_enc2(r2)
        l3 = self.l_enc2(l2)
        enc_fa3 = self.bagm2(r3, l3)

        l4 = self.l_enc3(l3)
        r4_f = self.scmm_enc3(r3, l4)

        up_64_l, b_l = self.bottle_l(l4)
        up_64_r = self.bottle_r(r4_f, b_l)

        # --- Decoder Path ---
        dec_l4 = self.l_dec_fuse3(torch.cat([up_64_l, l4], 1))
        up_128_r = self.scmm_dec1(up_64_r, dec_l4)

        up_128_l = self.l_dec1(dec_l4)
        dec_l3 = self.l_dec_fuse2(torch.cat([up_128_l, l3], 1))
        d_aff3 = self.bagm3(up_128_r, dec_l3)
        feat_d3 = self.rgb_reduce3(torch.cat([d_aff3, enc_fa3], 1))

        up_256_r = self.rgb_dec2(feat_d3)
        up_256_l = self.l_dec2(dec_l3)
        dec_l2 = self.l_dec_fuse1(torch.cat([up_256_l, l2], 1))
        d_aff2 = self.bagm4(up_256_r, dec_l2)
        feat_d2 = self.rgb_reduce2(torch.cat([d_aff2, enc_fa2], 1))

        up_512_r = self.rgb_dec3(feat_d2)
        up_512_l = self.l_dec3(dec_l2)

        out_rgb = self.tanh(self.rgb_proj2(torch.cat([up_512_r, r1], 1)) + x)
        out_l = self.tanh(self.l_proj2(torch.cat([up_512_l, l1], 1)))
        return out_rgb, out_l


##############################################################################
# Classes: Loss
##############################################################################

class Vgg19(nn.Module):
    def __init__(self, requires_grad=False):
        super(Vgg19, self).__init__()
        vgg_pretrained_features = models.vgg19(pretrained=True).features
        self.slice1 = nn.Sequential(*[vgg_pretrained_features[x] for x in range(2)])
        self.slice2 = nn.Sequential(*[vgg_pretrained_features[x] for x in range(2, 7)])
        self.slice3 = nn.Sequential(*[vgg_pretrained_features[x] for x in range(7, 12)])
        self.slice4 = nn.Sequential(*[vgg_pretrained_features[x] for x in range(12, 21)])
        self.slice5 = nn.Sequential(*[vgg_pretrained_features[x] for x in range(21, 30)])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h1 = self.slice1(X);
        h2 = self.slice2(h1);
        h3 = self.slice3(h2);
        h4 = self.slice4(h3);
        h5 = self.slice5(h4)
        return [h1, h2, h3, h4, h5]


class VGGLoss(nn.Module):
    def __init__(self, gpu_ids):
        super(VGGLoss, self).__init__()
        self.vgg = Vgg19().cuda()
        self.criterion = nn.L1Loss()
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]

    def forward(self, x, y):
        x_vgg, y_vgg = self.vgg(x), self.vgg(y)
        return sum(self.weights[i] * self.criterion(x_vgg[i], y_vgg[i].detach()) for i in range(len(x_vgg)))


class ColorRatioLoss(nn.Module):
    def __init__(self, eps=1e-5):
        super(ColorRatioLoss, self).__init__()
        self.eps = eps

    def forward(self, output_tensor, reference_tensor):
        out = (output_tensor + 1) / 2
        ref = (reference_tensor + 1) / 2
        out_ratio = out / (torch.sum(out, dim=1, keepdim=True) + self.eps)
        ref_ratio = ref / (torch.sum(ref, dim=1, keepdim=True) + self.eps)
        return F.l1_loss(out_ratio, ref_ratio)



