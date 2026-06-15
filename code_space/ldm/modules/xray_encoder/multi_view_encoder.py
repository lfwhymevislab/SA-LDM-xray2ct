import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class EMA(nn.Module):
    def __init__(self, channels, factor=32):
        super().__init__()
        self.groups = factor
        if channels // self.groups <= 0:
            raise ValueError("channels must be greater than or equal to groups")
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)

        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        y1 = torch.matmul(x11, x12)

        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        y2 = torch.matmul(x21, x22)

        weights = (y1 + y2).reshape(b * self.groups, 1, h, w).sigmoid()
        return (group_x * weights).reshape(b, c, h, w)


class EMABlock(nn.Module):
    def __init__(self, channels, num_ema=2, factor=32):
        super().__init__()
        self.ema_modules = nn.ModuleList([EMA(channels, factor=factor) for _ in range(num_ema)])
        self.fusion = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        for ema in self.ema_modules:
            x = ema(x)
        x = self.norm(self.fusion(x))
        return self.relu(x + identity)


class DownEMA(nn.Module):
    def __init__(self, in_channels, out_channels, use_ema=True, num_ema=2):
        super().__init__()
        self.downsample = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)
        self.use_ema = use_ema
        if use_ema:
            self.ema_block = EMABlock(out_channels, num_ema=num_ema)

    def forward(self, x):
        x = self.conv(self.downsample(x))
        if self.use_ema:
            x = self.ema_block(x)
        return x


class UpEMA(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, use_ema=True, num_ema=2):
        super().__init__()
        self.use_ema = use_ema
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
        if use_ema:
            self.ema_block = EMABlock(out_channels, num_ema=num_ema)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = self.conv(torch.cat([x2, x1], dim=1))
        if self.use_ema:
            x = self.ema_block(x)
        return x


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        _, c, _, _ = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, c, 1, 1) * y + bias.view(1, c, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, -1, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)
        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1.0 / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        gw = (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0)
        gb = grad_output.sum(dim=3).sum(dim=2).sum(dim=0)
        return gx, gw, gb, None


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class CVIM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.scale = c ** -0.5
        self.norm_l = LayerNorm2d(c)
        self.norm_r = LayerNorm2d(c)
        self.l_proj1 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=True),
            nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=True),
        )
        self.r_proj1 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=True),
            nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=True),
        )
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.l_proj2 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=True),
            nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=True),
        )
        self.r_proj2 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=True),
            nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=True),
        )
        self.l_proj3 = nn.Conv2d(c, c, kernel_size=1)
        self.r_proj3 = nn.Conv2d(c, c, kernel_size=1)

    def forward(self, x_l, x_r):
        q_l = self.l_proj1(self.norm_l(x_l)).permute(0, 2, 3, 1)
        q_r_t = self.r_proj1(self.norm_r(x_r)).permute(0, 2, 1, 3)
        v_l = self.l_proj2(x_l).permute(0, 2, 3, 1)
        v_r = self.r_proj2(x_r).permute(0, 2, 3, 1)

        attention = torch.matmul(q_l, q_r_t) * self.scale
        f_r2l = torch.matmul(torch.softmax(attention, dim=-1), v_r)
        f_l2r = torch.matmul(torch.softmax(attention.permute(0, 1, 3, 2), dim=-1), v_l)
        f_r2l = self.l_proj3(f_r2l.permute(0, 3, 1, 2)) * self.beta
        f_l2r = self.r_proj3(f_l2r.permute(0, 3, 1, 2)) * self.gamma
        return x_l + f_r2l, x_r + f_l2r


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class EnhancedUNet(nn.Module):
    def __init__(self, n_classes, bilinear=False, use_ema=True, num_ema_per_block=2, drop_out=0.2):
        super().__init__()
        factor = 2 if bilinear else 1
        self.down1 = DownEMA(64, 128, use_ema, num_ema_per_block)
        self.down2 = DownEMA(128, 256, use_ema, num_ema_per_block)
        self.down3 = DownEMA(256, 512, use_ema, num_ema_per_block)
        self.down4 = DownEMA(512, 1024 // factor, use_ema, num_ema_per_block)
        self.up1 = UpEMA(1024, 512 // factor, bilinear, use_ema, num_ema_per_block)
        self.up2 = UpEMA(512, 256 // factor, bilinear, use_ema, num_ema_per_block)
        self.up3 = UpEMA(256, 128 // factor, bilinear, use_ema, num_ema_per_block)
        self.up4 = UpEMA(128, 128, bilinear, use_ema, num_ema_per_block)
        self.avg_pool_g = nn.AdaptiveAvgPool2d(1)
        self.global_path = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(drop_out),
            nn.Linear(512, 128),
        )
        self.outc = OutConv(128, n_classes)

    def forward(self, x):
        x1 = x
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        g_f = torch.flatten(self.avg_pool_g(x5), 1)
        g_f = self.global_path(g_f)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x).float(), g_f.float()


class MultiViewEncoder(nn.Module):
    def __init__(
        self,
        n_view=2,
        in_channels=1,
        init_channels=64,
        out_channels=64,
        final_out_channels=128,
        drop_out=0.0,
        use_unet_type="ema",
    ):
        super().__init__()
        if n_view != 2:
            raise ValueError("MultiViewEncoder currently expects exactly two views.")
        if use_unet_type != "ema":
            raise ValueError("The release condition path keeps only use_unet_type='ema'.")

        self.n_view = n_view
        self.view0_encoder = DoubleConv(in_channels, init_channels, kernel_size=7)
        self.view1_encoder = DoubleConv(in_channels, init_channels, kernel_size=7)
        self.cross_view_interactor = CVIM(c=out_channels)
        self.share_encoder_decoder = EnhancedUNet(
            n_classes=final_out_channels,
            bilinear=False,
            num_ema_per_block=2,
            drop_out=drop_out,
        )

    def multi_view_encoder(self, projs):
        view0_feats = self.view0_encoder(projs[:, 0, ...])
        view1_feats = self.view1_encoder(projs[:, 1, ...])
        view0_feats, view1_feats = self.cross_view_interactor(view0_feats, view1_feats)
        b, c, h, w = view0_feats.shape
        feats = torch.cat([view0_feats.unsqueeze(1), view1_feats.unsqueeze(1)], dim=1)
        return feats.reshape(-1, c, h, w)

    def forward(self, projs):
        feats = self.multi_view_encoder(projs)
        return self.share_encoder_decoder(feats)


MultiView_Unet = MultiViewEncoder
