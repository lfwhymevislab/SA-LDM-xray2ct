import torch
from torch import nn
import torch.nn.functional as F

from ldm.modules.losses.lpips import LPIPS
from ldm.modules.discriminator.model import NLayerDiscriminator, NLayerDiscriminator3D, weights_init
from ldm.modules.losses.focal_frequency_loss import FocalFrequencyLoss
def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1. - logits_real))
    loss_fake = torch.mean(F.relu(1. + logits_fake))
    d_loss = 0.5 * (loss_real + loss_fake)
    return d_loss

def vanilla_d_loss(logits_real, logits_fake):
    d_loss = 0.5 * (
        torch.mean(torch.nn.functional.softplus(-logits_real)) +
        torch.mean(torch.nn.functional.softplus(logits_fake)))
    return d_loss

def hinge_d_loss_with_exemplar_weights(logits_real, logits_fake, weights):
    assert weights.shape[0] == logits_real.shape[0] == logits_fake.shape[0]
    loss_real = torch.mean(F.relu(1. - logits_real), dim=[1,2,3])
    loss_fake = torch.mean(F.relu(1. + logits_fake), dim=[1,2,3])
    loss_real = (weights * loss_real).sum() / weights.sum()
    loss_fake = (weights * loss_fake).sum() / weights.sum()
    d_loss = 0.5 * (loss_real + loss_fake)
    return d_loss

def adopt_weight(weight, global_step, threshold=0, value=0.):
    if global_step < threshold:
        weight = value
    return weight

def measure_perplexity(predicted_indices, n_embed):
    # src: https://github.com/karpathy/deep-vector-quantization/blob/main/model.py
    # eval cluster perplexity. when perplexity == num_embeddings then all clusters are used exactly equally
    encodings = F.one_hot(predicted_indices, n_embed).float().reshape(-1, n_embed)
    avg_probs = encodings.mean(0)
    perplexity = (-(avg_probs * torch.log(avg_probs + 1e-10)).sum()).exp()
    cluster_use = torch.sum(avg_probs > 0)
    return perplexity, cluster_use

def l1(x, y):
    return torch.abs(x-y)

def l2(x, y):
    return torch.pow((x-y), 2)

class VQLPIPSWithDiscriminator(nn.Module):
    def __init__(self, disc_start, codebook_weight=1.0, pixelloss_weight=1.0,
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 ct_disc_weight=1.0, perceptual_weight=1.0, use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge", n_classes=None, perceptual_loss="lpips",
                 pixel_loss="l1" , dwt_weight=1.0):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        assert perceptual_loss in ["lpips", "clips", "dists"]
        assert pixel_loss in ["l1", "l2"]
        self.codebook_weight = codebook_weight
        self.pixel_weight = pixelloss_weight
        if perceptual_weight > 0 and perceptual_loss == "lpips":
            print(f"{self.__class__.__name__}: Running with LPIPS.")
            self.perceptual_loss = LPIPS().eval()
        elif perceptual_weight == 0:
            self.perceptual_loss = None
        else:
            raise ValueError(f"Unknown perceptual loss: >> {perceptual_loss} <<")
        self.perceptual_weight = perceptual_weight

        if pixel_loss == "l1":
            self.pixel_loss = l1
        else:
            self.pixel_loss = l2
        self.dwt_weight = dwt_weight
        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.ct_discriminator = NLayerDiscriminator3D(input_nc=disc_in_channels,
                                                      n_layers=disc_num_layers,
                                                      ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.discriminator_weight_3d = ct_disc_weight
        self.disc_conditional = disc_conditional
        self.n_classes = n_classes

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * ((self.discriminator_weight + self.discriminator_weight_3d) / 2.0)
        return d_weight

    def forward(self, codebook_loss, inputs, reconstructions, optimizer_idx,
                global_step, dwt_gt=None , dwt_rec=None ,last_layer=None, cond=None, split="train", predicted_indices=None):
        B, C, D, H, W = inputs.shape
        rec_loss = self.pixel_loss(inputs.contiguous(), reconstructions.contiguous())
        
        # Selects one random 2D image from each 3D Image
        frame_idx = torch.randint(0, D, [B]).cuda()
        frame_idx_selected = frame_idx.reshape(-1, 1, 1, 1, 1).repeat(1, C, 1, H, W)
        frames = torch.gather(inputs, 2, frame_idx_selected).squeeze(2)
        frames_recon = torch.gather(reconstructions, 2, frame_idx_selected).squeeze(2)
        
        dwt_loss = torch.tensor(0.0 , device=inputs.device)

        if dwt_gt is not None and dwt_rec is not None:
            dwt_loss = self.pixel_loss(dwt_rec.contiguous(), dwt_gt.contiguous())
            dwt_loss = torch.mean(dwt_loss)
            print(" dwt_loss : " , dwt_loss )
        if optimizer_idx == 0:
            if self.perceptual_weight > 0:
                p_loss = self.perceptual_loss(frames.contiguous(), frames_recon.contiguous())
                rec_loss = rec_loss + self.perceptual_weight * p_loss
            else:
                p_loss = torch.tensor([0.0])

            nll_loss = rec_loss
            nll_loss = torch.mean(nll_loss)
            if dwt_gt is not None and dwt_rec is not None:
                #pdb.set_trace()
                nll_loss = nll_loss + self.dwt_weight* dwt_loss



            # Discriminator loss (turned on after a certain epoch)
            logits_image_fake = self.discriminator(frames_recon.contiguous())
            logits_ct_fake = self.ct_discriminator(reconstructions.contiguous())
            g_image_loss = -torch.mean(logits_image_fake)
            g_ct_loss = -torch.mean(logits_ct_fake)
            #pdb.set_trace() 
            g_loss = self.discriminator_weight * g_image_loss + self.discriminator_weight_3d * g_ct_loss


            try:
                d_weight = self.calculate_adaptive_weight(nll_loss, g_loss, last_layer=last_layer)
            except RuntimeError:
                assert not self.training
                d_weight = torch.tensor(0.0)

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            loss = nll_loss + d_weight * disc_factor * g_loss + self.codebook_weight * codebook_loss.mean()

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_loss".format(split): codebook_loss.detach().mean(),
                   "{}/nll_loss".format(split): nll_loss.detach().mean(),
                   "{}/rec_loss".format(split): rec_loss.detach().mean(),
                   "{}/p_loss".format(split): p_loss.detach().mean(),
                   "{}/dwt_loss".format(split): dwt_loss.detach().mean(),  # 添加DWT损失日志
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            if predicted_indices is not None:
                assert self.n_classes is not None
                with torch.no_grad():
                    perplexity, cluster_usage = measure_perplexity(predicted_indices, self.n_classes)
                log[f"{split}/perplexity"] = perplexity
                log[f"{split}/cluster_usage"] = cluster_usage
            return loss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            logits_image_real = self.discriminator(frames.detach())
            logits_ct_real = self.ct_discriminator(inputs.detach())

            logits_image_fake = self.discriminator(frames_recon.detach())
            logits_ct_fake = self.ct_discriminator(reconstructions.detach())

            d_image_loss = self.disc_loss(logits_image_real, logits_image_fake)
            d_ct_loss = self.disc_loss(logits_ct_real, logits_ct_fake)

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            d_loss = disc_factor * \
                     (self.discriminator_weight * d_image_loss +
                        self.discriminator_weight_3d * d_ct_loss)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_image_real".format(split): logits_image_real.detach().mean(),
                   "{}/logits_image_fake".format(split): logits_image_fake.detach().mean(),
                   "{}/logits_ct_real".format(split): logits_ct_real.detach().mean(),
                   "{}/logits_ct_fake".format(split): logits_ct_fake.detach().mean()
                   }
            return d_loss, log
class SimpleVAELoss(nn.Module):
    def __init__(self, logvar_init=0.0, kl_weight=1.0, pixelloss_weight=1.0,
                 perceptual_weight=1.0, pixel_loss="l1"):

        super().__init__()
        assert pixel_loss in ["l1", "l2"]
        self.kl_weight = kl_weight
        self.pixel_weight = pixelloss_weight
        # self.perceptual_loss = LPIPS().eval()
        # self.perceptual_weight = perceptual_weight

        if pixel_loss == "l1":
            self.pixel_loss = l1
        else:
            self.pixel_loss = l2

        # output log variance
        self.logvar = nn.Parameter(torch.ones(size=()) * logvar_init)

    def forward(self, inputs, reconstructions, posteriors, split="train", weights=None):
        # 计算重建损失
        rec_loss = self.pixel_loss(inputs.contiguous(), reconstructions.contiguous())
        
        # 如果配置了感知损失权重，添加感知损失
        # if self.perceptual_weight > 0:
        #     p_loss = self.perceptual_loss(inputs.contiguous(), reconstructions.contiguous())
        #     rec_loss = rec_loss + self.perceptual_weight * p_loss

        # 计算负对数似然损失
        nll_loss = rec_loss / torch.exp(self.logvar) + self.logvar

        # 如果提供了权重，应用权重
        weighted_nll_loss = nll_loss
        if weights is not None:
            weighted_nll_loss = weights * nll_loss
        
        # 计算平均损失
        weighted_nll_loss = torch.mean(weighted_nll_loss)
        nll_loss = torch.mean(nll_loss)

        # 计算KL散度损失
        kl_loss = posteriors.kl()
        kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]

        # 组合损失：重建损失 + KL散度损失
        loss = weighted_nll_loss + self.kl_weight * kl_loss

        # 记录日志
        log = {
            "{}/total_loss".format(split): loss.clone().detach().mean(), 
            "{}/logvar".format(split): self.logvar.detach(),
            "{}/kl_loss".format(split): kl_loss.detach().mean(), 
            "{}/nll_loss".format(split): nll_loss.detach().mean(),
            "{}/rec_loss".format(split): rec_loss.detach().mean(),
        }
        
        return loss, log
class LPIPSWithDiscriminator(nn.Module):
    def __init__(self, disc_start, logvar_init=0.0, kl_weight=1.0, pixelloss_weight=1.0,
                 disc_num_layers=3, disc_in_channels=1, disc_factor=1.0, disc_weight=1.0,
                 perceptual_weight=1.0, use_actnorm=False, disc_conditional=False,disc_ndf=32,
                 disc_loss="hinge", pixel_loss="l1"):

        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        assert pixel_loss in ["l1", "l2"]
        self.kl_weight = kl_weight
        self.pixel_weight = pixelloss_weight
        self.perceptual_loss = LPIPS().eval()
        self.perceptual_weight = perceptual_weight

        if pixel_loss == "l1":
            self.pixel_loss = l1
        else:
            self.pixel_loss = l2

        # output log variance
        self.logvar = nn.Parameter(torch.ones(size=()) * logvar_init)


        self.ct_discriminator = NLayerDiscriminator3D(input_nc=disc_in_channels,
                                                      n_layers=disc_num_layers,
                                                      ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        self.disc_loss = hinge_d_loss if disc_loss == "hinge" else vanilla_d_loss
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight

    def forward(self, inputs, reconstructions, posteriors, optimizer_idx,
                global_step, last_layer=None, cond=None, split="train",
                weights=None):
        rec_loss = self.pixel_loss(inputs.contiguous(), reconstructions.contiguous())
        if self.perceptual_weight > 0:
            p_loss = self.perceptual_loss(inputs.contiguous(), reconstructions.contiguous())
            rec_loss = rec_loss + self.perceptual_weight * p_loss

        nll_loss = rec_loss / torch.exp(self.logvar) + self.logvar

        weighted_nll_loss = nll_loss
        if weights is not None:
            weighted_nll_loss = weights*nll_loss

        # weighted_nll_loss = torch.sum(weighted_nll_loss) / weighted_nll_loss.shape[0]
        # nll_loss = torch.sum(nll_loss) / nll_loss.shape[0]
        
        weighted_nll_loss = torch.mean(weighted_nll_loss)
        nll_loss = torch.mean(nll_loss)

        kl_loss = posteriors.kl()
        kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]

        # now the GAN part
        if optimizer_idx == 0:
            # generator update

            logits_ct_fake = self.ct_discriminator(reconstructions.contiguous())
            g_loss = -torch.mean(logits_ct_fake)


            if self.disc_factor > 0.0:
                try:
                    d_weight = self.calculate_adaptive_weight(nll_loss, g_loss, last_layer=last_layer)
                except RuntimeError:
                    assert not self.training
                    d_weight = torch.tensor(0.0)
            else:
                d_weight = torch.tensor(0.0)

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            loss = weighted_nll_loss + self.kl_weight * kl_loss + d_weight * disc_factor * g_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(), "{}/logvar".format(split): self.logvar.detach(),
                   "{}/kl_loss".format(split): kl_loss.detach().mean(), "{}/nll_loss".format(split): nll_loss.detach().mean(),
                   "{}/rec_loss".format(split): rec_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            return loss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None:
                logits_real = self.ct_discriminator(inputs.contiguous().detach())
                logits_fake = self.ct_discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.ct_discriminator(torch.cat((inputs.contiguous().detach(), cond), dim=1))
                logits_fake = self.ct_discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


class SimpleVQLoss(torch.nn.Module):
    """简化的VQ-VAE损失函数，仅包含像素重建损失和码本损失"""
    def __init__(self, pixel_weight=1.0, pixel_loss='l1',
                       perceptual_weight=0.0 , use_freq_loss=False , 
                       freq_loss_weight=None , sample_slices=3 ,
                       codebook_weight=1.0):
        super().__init__()
        self.pixel_weight = pixel_weight
        if pixel_loss == "l1":
            self.pixel_loss = l1
        else:
            self.pixel_loss = l2
        self.codebook_weight = codebook_weight
        self.perceptual_weight = perceptual_weight
        
        self.use_freq_loss = use_freq_loss
        if self.use_freq_loss:
            self.freq_loss = FocalFrequencyLoss(loss_weight=freq_loss_weight)
            self.sample_slices = sample_slices 
        
        # 初始化LPIPS（如果需要感知损失）
        #if perceptual_weight > 0:
            #from ldm.modules.losses.lpips import LPIPS
            #self.perceptual_loss = LPIPS().eval()
        #else:
        #    self.perceptual_loss = None

    def _get_slices_indices(self, dim_size):
        """
        在给定维度上选择采样切片的索引
        对于较小的维度，可能会减少采样数量
        """
        max_slices = min(self.sample_slices, dim_size)
        if max_slices == 1:
            # 如果只能采样一个切片，就取中间的
            return [dim_size // 2]
        elif max_slices == 2:
            # 如果只能采样两个切片，取1/3和2/3位置
            return [dim_size // 3, 2 * dim_size // 3]
        else:
            # 否则均匀采样
            return [int(i * dim_size / (max_slices + 1)) for i in range(1, max_slices + 1)]
    
    def calculate_freq_loss(self, inputs, reconstructions):
        """
        计算三个坐标轴方向上的频率损失
        Args:
            inputs (torch.Tensor): 形状为 [B, C, D, H, W] 的输入体积
            reconstructions (torch.Tensor): 形状为 [B, C, D, H, W] 的重建体积
        Returns:
            torch.Tensor: 平均频率损失
        """
        B, C, D, H, W = inputs.shape
        freq_losses = []
        # 1. 沿轴向（Axial）采样并计算频率损失 - D方向上的切片是[B,C,H,W]
        axial_indices = self._get_slices_indices(D)
        for d_idx in axial_indices:
            inputs_slice = inputs[:, :, d_idx]
            recon_slice = reconstructions[:, :, d_idx]
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 2. 沿矢状面（Sagittal）采样并计算频率损失 - W方向上的切片是[B,C,D,H]
        sagittal_indices = self._get_slices_indices(W)
        for w_idx in sagittal_indices:
            # 提取切片并重新排列维度为[B,C,H,D]以便FFT处理
            inputs_slice = inputs[:, :, :, :, w_idx].permute(0, 1, 3, 2)
            recon_slice = reconstructions[:, :, :, :, w_idx].permute(0, 1, 3, 2)
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 3. 沿冠状面（Coronal）采样并计算频率损失 - H方向上的切片是[B,C,D,W]
        coronal_indices = self._get_slices_indices(H)
        for h_idx in coronal_indices:
            # 提取切片并重新排列维度为[B,C,W,D]以便FFT处理
            inputs_slice = inputs[:, :, :, h_idx, :].permute(0, 1, 3, 2)
            recon_slice = reconstructions[:, :, :, h_idx, :].permute(0, 1, 3, 2)
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 计算所有切片的平均频率损失
        if len(freq_losses) > 0:
            return torch.mean(torch.stack(freq_losses))
        else:
            # 如果没有计算任何频率损失（这种情况不应该发生）
            return torch.tensor(0.0, device=inputs.device)    
    def forward(self, codebook_loss, inputs, reconstructions,split):
        """计算损失
        Args:
            codebook_loss (torch.Tensor): 码本损失
            inputs (torch.Tensor): 输入图像
            reconstructions (torch.Tensor): 重建图像
        Returns:
            tuple: (total_loss, log_dict) 总损失和日志字典
        """
        # 计算像素重建损失
        #inputs.shape
        rec_loss = self.pixel_loss(inputs.contiguous(), reconstructions.contiguous())
        
        nll_loss = rec_loss
        nll_loss = torch.mean(nll_loss)
        #rec_loss = torch.abs(inputs - reconstructions).mean()
        



        # 计算总损失
        loss = self.pixel_weight * nll_loss  + self.codebook_weight * codebook_loss.mean() 
        
        # 记录日志
        log_dict = {
            "{}/total_loss".format(split): loss.detach().mean(),
            "{}/rec_loss".format(split): nll_loss.detach().mean(),
            "{}/quant_loss".format(split): codebook_loss.detach().mean()
        }
        
            
        return loss, log_dict



class Dual_DecoderVQLoss(torch.nn.Module):
    """简化的VQ-VAE损失函数，仅包含像素重建损失和码本损失"""
    def __init__(self, xray_reconstruct_weight=1.0 , ct_rec_weight=1.0,use_freq_loss=False ,use_xrec_loss=False , freq_loss_weight=None ,use_multi_scale=False , reconstruction_loss='l2'):
        super().__init__()
        self.use_xrec_loss = use_xrec_loss
        if self.use_xrec_loss:
            self.xray_reconstruct_weight = xray_reconstruct_weight
        else:
            self.xray_reconstruct_weight = 0.0
        self.ct_rec_weight = ct_rec_weight
        self.use_freq_loss = use_freq_loss
        self.use_multi_scale = use_multi_scale
        if reconstruction_loss == 'l1':
            self.rec_loss = F.l1_loss
        elif reconstruction_loss == 'l2':
            self.rec_loss = F.mse_loss
        if self.use_freq_loss:
            self.freq_loss = FocalFrequencyLoss(loss_weight=freq_loss_weight)
        
        # 初始化LPIPS（如果需要感知损失）
        #if perceptual_weight > 0:
            #from ldm.modules.losses.lpips import LPIPS
            #self.perceptual_loss = LPIPS().eval()
        #else:
        #    self.perceptual_loss = None

    
    def calculate_freq_loss(self, inputs, reconstructions):
        """
        计算三个坐标轴方向上的频率损失
        Args:
            inputs (torch.Tensor): 形状为 [B, C, D, H, W] 的输入体积
            reconstructions (torch.Tensor): 形状为 [B, C, D, H, W] 的重建体积
        Returns:
            torch.Tensor: 平均频率损失
        """
        B, C, D, H, W = inputs.shape
        freq_losses = []
        # 1. 沿轴向（Axial）采样并计算频率损失 - D方向上的切片是[B,C,H,W]
        axial_indices = self._get_slices_indices(D)
        for d_idx in axial_indices:
            inputs_slice = inputs[:, :, d_idx]
            recon_slice = reconstructions[:, :, d_idx]
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 2. 沿矢状面（Sagittal）采样并计算频率损失 - W方向上的切片是[B,C,D,H]
        sagittal_indices = self._get_slices_indices(W)
        for w_idx in sagittal_indices:
            # 提取切片并重新排列维度为[B,C,H,D]以便FFT处理
            inputs_slice = inputs[:, :, :, :, w_idx].permute(0, 1, 3, 2)
            recon_slice = reconstructions[:, :, :, :, w_idx].permute(0, 1, 3, 2)
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 3. 沿冠状面（Coronal）采样并计算频率损失 - H方向上的切片是[B,C,D,W]
        coronal_indices = self._get_slices_indices(H)
        for h_idx in coronal_indices:
            # 提取切片并重新排列维度为[B,C,W,D]以便FFT处理
            inputs_slice = inputs[:, :, :, h_idx, :].permute(0, 1, 3, 2)
            recon_slice = reconstructions[:, :, :, h_idx, :].permute(0, 1, 3, 2)
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 计算所有切片的平均频率损失
        if len(freq_losses) > 0:
            return torch.mean(torch.stack(freq_losses))
        else:
            # 如果没有计算任何频率损失（这种情况不应该发生）
            return torch.tensor(0.0, device=inputs.device)    
    def forward(self, ct_rec, ct_gt, xray_rec=None, xray_gt=None, vq_loss=None, multi_scale_rec=None, multi_scale_rec_gt=None):
        """计算损失
        Args:
            ct_rec (dict): 包含各尺度CT重建结果的字典
            ct_gt (dict): 包含各尺度CT真实值的字典
            xray_rec (dict): 包含X光重建结果的字典
            xray_gt (torch.Tensor): X光真实值
            vq_loss (tuple): VQ-VAE损失的三个组成部分
            multi_scale_rec (dict, optional): 多尺度重建结果
            multi_scale_rec_gt (dict, optional): 多尺度真实值
        Returns:
            tuple: (total_loss, log_dict) 总损失和日志字典
        """
        # 计算像素重建损失
        #pdb.set_trace()
        if 'ori_scale' in ct_rec and len(ct_rec) > 1:  # 存在多尺度重建
            # 初始化多尺度损失
            multi_scale_losses = {}
            total_multi_scale_loss = 0.0

            rec_list = [ct_gt['ori'], ct_gt['scale_0'], ct_gt['scale_1']]
            gt_list =  [ct_rec['ori_scale'],ct_rec['level_1'], ct_rec['level_0']]

            if 'ori_scale' in ct_rec and len(ct_rec) > 1:  # 存在多尺度重建
                # 初始化多尺度损失
                multi_scale_losses = {}
                total_multi_scale_loss = 0.0
                
                # 定义不同尺度的权重
                weight_list = [1.0, 0.5, 0.25]  # 分别对应原始尺度、中等尺度、最低尺度的权重
                
                # 使用手动创建的列表计算损失
                rec_list = [ct_gt['ori'], ct_gt['scale_0'], ct_gt['scale_1']]
                gt_list = [ct_rec['ori_scale'], ct_rec['level_1'], ct_rec['level_0']]
                scale_names = ['ori_scale', 'level_1', 'level_0']
                #pdb.set_trace()
                # 计算每个尺度的损失
                for i in range(len(rec_list)):
                    scale_key = scale_names[i]
                    scale_weight = weight_list[i]
                    #pdb.set_trace()
                    # 计算当前尺度的重建损失
                    scale_loss = self.rec_loss(gt_list[i].contiguous(), rec_list[i].contiguous())
                    
                    # 保存损失和添加到总损失
                    multi_scale_losses[f"{scale_key}_loss"] = scale_loss
                    total_multi_scale_loss += scale_weight * scale_loss
                
                # 计算加权平均的多尺度损失
                if multi_scale_losses:
                    total_weight = sum(weight_list[:len(multi_scale_losses)])
                    ct_rec_loss = total_multi_scale_loss / total_weight
                else:
                    # 退化为只使用原始尺度
                    ct_rec_loss = self.rec_loss(ct_rec['ori_scale'].contiguous(), ct_gt['ori'].contiguous())
            else:
                # 只有单一尺度的情况
                ct_rec_ori = ct_rec['ori_scale']
                ct_gt_ori = ct_gt['ori']
                ct_rec_loss = self.rec_loss(ct_rec_ori.contiguous(), ct_gt_ori.contiguous())
        #pdb.set_trace()
        # 计算频率损失（如果启用）
        freq_loss = torch.tensor(0.0, device=ct_rec_loss.device)
        if self.use_freq_loss:
            freq_loss = self.calculate_freq_loss(ct_rec, ct_gt)
        
        # 计算X光重建损失
        if self.use_xrec_loss:
            view0_gt = xray_gt[:, 0, ...]  # B, C, H, W
            view1_gt = xray_gt[:, 1, ...]  # B, C, H, W
            view0_rec_loss = torch.abs(xray_rec['xray_0_rec'] - view0_gt).mean()
            view1_rec_loss = torch.abs(xray_rec['xray_1_rec'] - view1_gt).mean()
            xray_rec_loss = (view0_rec_loss + view1_rec_loss) / 2
        else:
            xray_rec_loss = torch.tensor(0.0 , device=freq_loss.device)

        #pdb.set_trace()
        # 计算总损失
        loss = self.ct_rec_weight * ct_rec_loss + \
            self.xray_reconstruct_weight * xray_rec_loss + \
            vq_loss.mean() + \
            freq_loss
        
        # 记录日志
        log_dict = {
            "train/total_loss": loss.detach().mean(),
            "train/ct_rec_loss": ct_rec_loss.detach().mean(),
            "train/freq_loss": freq_loss.detach().mean(),
            "train/xray_rec_loss": xray_rec_loss.detach().mean(),
            "train/vq_loss": vq_loss.detach().mean(),
        }
        #pdb.set_trace()
        # 添加每个尺度的损失到日志
        if 'ori_scale' in ct_rec and len(ct_rec) > 1:
            for scale_key, scale_loss in multi_scale_losses.items():
                log_dict[f"train/{scale_key}"] = scale_loss.detach().mean()
        
        return loss, log_dict
    
class Dual_Multi_Scale_DecoderVQLoss(torch.nn.Module):
    """简化的VQ-VAE损失函数，仅包含像素重建损失和码本损失"""
    def __init__(self, xray_reconstruct_weight=1.0, ct_rec_weight=1.0, use_freq_loss=False, use_xrec_loss=False, freq_loss_weight=None, use_multi_scale=False, reconstruction_loss='l2'):
        super().__init__()
        self.use_xrec_loss = use_xrec_loss
        if self.use_xrec_loss:
            self.xray_reconstruct_weight = xray_reconstruct_weight
        else:
            self.xray_reconstruct_weight = 0.0
        self.ct_rec_weight = ct_rec_weight
        self.use_freq_loss = use_freq_loss
        self.use_multi_scale = use_multi_scale
        if reconstruction_loss == 'l1':
            self.rec_loss = F.l1_loss
        elif reconstruction_loss == 'l2':
            self.rec_loss = F.mse_loss
        if self.use_freq_loss:
            self.freq_loss = FocalFrequencyLoss(loss_weight=freq_loss_weight)
        
        # 初始化LPIPS（如果需要感知损失）
        #if perceptual_weight > 0:
            #from ldm.modules.losses.lpips import LPIPS
            #self.perceptual_loss = LPIPS().eval()
        #else:
        #    self.perceptual_loss = None

    def _get_slices_indices(self, dimension_size):
        """
        获取要采样的切片索引
        Args:
            dimension_size (int): 维度的大小
        Returns:
            list: 要采样的索引列表
        """
        # 这里可以根据需要调整采样策略
        # 例如：可以均匀采样，或者选择特定位置
        # 此处简单地采样3个位置：开始、中间和结束附近
        if dimension_size <= 3:
            return list(range(dimension_size))
        else:
            return [0, dimension_size // 2, dimension_size - 1]
    
    def calculate_freq_loss(self, inputs, reconstructions):
        """
        计算三个坐标轴方向上的频率损失
        Args:
            inputs (torch.Tensor): 形状为 [B, C, D, H, W] 的输入体积
            reconstructions (torch.Tensor): 形状为 [B, C, D, H, W] 的重建体积
        Returns:
            torch.Tensor: 平均频率损失
        """
        B, C, D, H, W = inputs.shape
        freq_losses = []
        
        # 1. 沿轴向（Axial）采样并计算频率损失 - D方向上的切片是[B,C,H,W]
        axial_indices = self._get_slices_indices(D)
        for d_idx in axial_indices:
            inputs_slice = inputs[:, :, d_idx]
            recon_slice = reconstructions[:, :, d_idx]
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 2. 沿矢状面（Sagittal）采样并计算频率损失 - W方向上的切片是[B,C,D,H]
        sagittal_indices = self._get_slices_indices(W)
        for w_idx in sagittal_indices:
            # 提取切片并重新排列维度为[B,C,H,D]以便FFT处理
            inputs_slice = inputs[:, :, :, :, w_idx].permute(0, 1, 3, 2)
            recon_slice = reconstructions[:, :, :, :, w_idx].permute(0, 1, 3, 2)
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 3. 沿冠状面（Coronal）采样并计算频率损失 - H方向上的切片是[B,C,D,W]
        coronal_indices = self._get_slices_indices(H)
        for h_idx in coronal_indices:
            # 提取切片并重新排列维度为[B,C,W,D]以便FFT处理
            inputs_slice = inputs[:, :, :, h_idx, :].permute(0, 1, 3, 2)
            recon_slice = reconstructions[:, :, :, h_idx, :].permute(0, 1, 3, 2)
            freq_losses.append(self.freq_loss(recon_slice, inputs_slice))
        
        # 计算所有切片的平均频率损失
        if len(freq_losses) > 0:
            return torch.mean(torch.stack(freq_losses))
        else:
            # 如果没有计算任何频率损失（这种情况不应该发生）
            return torch.tensor(0.0, device=inputs.device)
            
    def forward(self, ct_rec, ct_gt, xray_rec=None, xray_gt=None, vq_loss=None, multi_scale_rec=None, multi_scale_rec_gt=None):
        """计算损失
        Args:
            ct_rec (dict): 包含各尺度CT重建结果的字典
            ct_gt (dict): 包含各尺度CT真实值的字典
            xray_rec (dict): 包含X光重建结果的字典
            xray_gt (torch.Tensor): X光真实值
            vq_loss (tuple): VQ-VAE损失的三个组成部分
            multi_scale_rec (dict, optional): 多尺度重建结果
            multi_scale_rec_gt (dict, optional): 多尺度真实值
        Returns:
            tuple: (total_loss, log_dict) 总损失和日志字典
        """
        # 初始化频率损失相关变量
        #pdb.set_trace()
        freq_loss = torch.tensor(0.0, device=ct_rec['ori_scale'].device)
        freq_losses_dict = {}
        
        if 'ori_scale' in ct_rec and len(ct_rec) > 1:  # 存在多尺度重建
            # 初始化多尺度损失
            multi_scale_losses = {}
            total_multi_scale_loss = 0.0
            total_multi_scale_freq_loss = 0.0
            
            # 定义不同尺度的权重
            weight_list = [1.0, 0.5, 0.25]  # 分别对应原始尺度、中等尺度、最低尺度的权重
            
            # 使用手动创建的列表计算损失
            rec_list = [ct_gt['ori'], ct_gt['scale_0'], ct_gt['scale_1']]
            gt_list = [ct_rec['ori_scale'], ct_rec['level_1'], ct_rec['level_0']]
            scale_names = ['ori_scale', 'level_1', 'level_0']
            
            # 计算每个尺度的损失
            for i in range(len(rec_list)):
                scale_key = scale_names[i]
                scale_weight = weight_list[i]
                
                # 计算当前尺度的重建损失
                scale_loss = self.rec_loss(gt_list[i].contiguous(), rec_list[i].contiguous())
                
                # 保存损失并添加到总损失
                multi_scale_losses[f"{scale_key}_loss"] = scale_loss
                total_multi_scale_loss += scale_weight * scale_loss
                
                # 如果启用了频率损失，则在每个尺度上计算频率损失
                if self.use_freq_loss:
                    scale_freq_loss = self.calculate_freq_loss(gt_list[i], rec_list[i])
                    freq_losses_dict[f"freq_loss_{scale_key}"] = scale_freq_loss
                    total_multi_scale_freq_loss += scale_weight * scale_freq_loss
            
            # 计算加权平均的多尺度损失
            if multi_scale_losses:
                total_weight = sum(weight_list[:len(multi_scale_losses)])
                ct_rec_loss = total_multi_scale_loss / total_weight
                
                # 如果启用了频率损失，计算加权平均的多尺度频率损失
                if self.use_freq_loss:
                    freq_loss = total_multi_scale_freq_loss / total_weight
            else:
                # 退化为只使用原始尺度
                ct_rec_loss = self.rec_loss(ct_rec['ori_scale'].contiguous(), ct_gt['ori'].contiguous())
                # 如果启用了频率损失，只在原始尺度上计算
                if self.use_freq_loss:
                    freq_loss = self.calculate_freq_loss(ct_gt['ori'], ct_rec['ori_scale'])
        else:
            # 只有单一尺度的情况
            ct_rec_ori = ct_rec['ori_scale']
            ct_gt_ori = ct_gt['ori']
            ct_rec_loss = self.rec_loss(ct_rec_ori.contiguous(), ct_gt_ori.contiguous())
            
            # 如果启用了频率损失，只在原始尺度上计算
            if self.use_freq_loss:
                freq_loss = self.calculate_freq_loss(ct_gt_ori, ct_rec_ori)
        
        # 计算X光重建损失
        if self.use_xrec_loss:
            view0_gt = xray_gt[:, 0, ...]  # B, C, H, W
            view1_gt = xray_gt[:, 1, ...]  # B, C, H, W
            view0_rec_loss = torch.abs(xray_rec['xray_0_rec'] - view0_gt).mean()
            view1_rec_loss = torch.abs(xray_rec['xray_1_rec'] - view1_gt).mean()
            xray_rec_loss = (view0_rec_loss + view1_rec_loss) / 2
        else:
            xray_rec_loss = torch.tensor(0.0, device=freq_loss.device)

        # 计算总损失
        loss = self.ct_rec_weight * ct_rec_loss + \
            self.xray_reconstruct_weight * xray_rec_loss + \
            vq_loss.mean() + \
            freq_loss
        
        # 记录日志
        log_dict = {
            "train/total_loss": loss.detach().mean(),
            "train/ct_rec_loss": ct_rec_loss.detach().mean(),
            "train/freq_loss": freq_loss.detach().mean(),
            "train/xray_rec_loss": xray_rec_loss.detach().mean(),
            "train/vq_loss": vq_loss.detach().mean(),
        }
        
        # 添加每个尺度的损失到日志
        if 'ori_scale' in ct_rec and len(ct_rec) > 1:
            for scale_key, scale_loss in multi_scale_losses.items():
                log_dict[f"train/{scale_key}"] = scale_loss.detach().mean()
            
            # 添加每个尺度的频率损失到日志
            if self.use_freq_loss:
                for freq_key, freq_scale_loss in freq_losses_dict.items():
                    log_dict[f"train/{freq_key}"] = freq_scale_loss.detach().mean()
        
        return loss, log_dict
    
class KL_Loss_And_Rec_Loss(torch.nn.Module):
    def __init__(self, logvar_init = 0.0 , kl_weight = 1.0 , pixel_weight = 1.0  ,reconstruction_loss='l1'):
        super().__init__()

        self.kl_weight = kl_weight
        self.pixel_weight = pixel_weight

        self.logvar = nn.Parameter(torch.ones(size=()) * logvar_init)
        if reconstruction_loss == 'l1':
            self.rec_loss = F.l1_loss
        elif reconstruction_loss == 'l2':
            self.rec_loss = F.mse_loss


    def forward(self, inputs, reconstructions, posteriors,
                global_step, last_layer=None, cond=None, split="train",
                weights=None):
        

        rec_loss_elements  = torch.abs(inputs.contiguous() - reconstructions.contiguous())
        #pdb.set_trace()
        n_elements_per_sample = inputs[0].numel()  # 单个样本中的元素数量
        total_elements = inputs.numel()  # 所有样本的总元素数        
        # 计算重建损失


        nll_loss = rec_loss_elements / torch.exp(self.logvar) + self.logvar
        

        if weights is not None:
            weighted_nll_loss = weights * nll_loss

        weighted_nll_loss = torch.sum(nll_loss) / total_elements
        
        mean_rec_loss = torch.sum(rec_loss_elements) / total_elements
        #pdb.set_trace()
        # 计算KL散度损失
        kl_loss = posteriors.kl()
        kl_loss = torch.sum(kl_loss) / kl_loss.shape[0] / n_elements_per_sample        

        loss = weighted_nll_loss + self.kl_weight * kl_loss

        # 日志记录
        log = {
            f"{split}/total_loss": loss.clone().detach().mean(),
            f"{split}/logvar": self.logvar.detach(),
            f"{split}/kl_loss":  kl_loss.detach().mean() * n_elements_per_sample,
            f"{split}/nll_loss": weighted_nll_loss.detach().mean(),
            f"{split}/rec_loss": mean_rec_loss.detach().mean(),
        }
        
        return loss, log


        
