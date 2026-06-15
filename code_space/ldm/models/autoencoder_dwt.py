import numpy as np
import torch
import pytorch_lightning as pl
import ptwt
from contextlib import contextmanager
from torch.optim.lr_scheduler import LambdaLR

from ldm.util import instantiate_from_config
from ldm.modules.ema import LitEma
from ldm.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer
from ldm.modules.diffusionmodules.model import Encoder, Decoder

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

class VQModel(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 scheduler_config=None,
                 lr_g_factor=1.0,
                 remap=None,
                 sane_index_shape=False, # tell vector quantizer to return indices as bhw
                 use_ema=False
                 ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_embed = n_embed
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.quantize = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap,
                                        sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv3d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv3d(embed_dim, ddconfig["z_channels"], 1)
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

        self.use_ema = use_ema
        if self.use_ema:
            self.model_ema = LitEma(self)
            print(f"Keeping EMAs of {len(list(self.model_ema.buffers()))}.")

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.scheduler_config = scheduler_config
        self.lr_g_factor = lr_g_factor
        self.val_metrics = {'psnr': [], 'ssim': []}

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.parameters())
            self.model_ema.copy_to(self)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self)

    def encode(self, x):
        #pdb.set_trace()
        h = self.encoder(x)
        #pdb.set_trace()
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        return quant, emb_loss, info

    def encode_to_prequant(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def decode_code(self, code_b):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input, return_pred_indices=False):
        quant, diff, ind = self.encode(input)
        dec = self.decode(quant)
        if return_pred_indices:
            return dec, diff, ind
        return dec, diff

    def get_input(self, batch, k):
        
        x = batch[k]
        return x 


    # sever verison for different version of dwt api
    # def get_dwt_(self, image, level=1, scale_factor=1.):
    #     """
    #     输入 image: [B, C, D, H, W]
    #     输出: 合并后的 DWT tensor: [B, C', D', H', W']
    #     """
    #     high_freq_keys = ['aad', 'ada', 'add', 'daa', 'dad', 'dda', 'ddd']
        
    #     assert image.ndim == 5, f"Expected 5D input [B,C,D,H,W], got {image.shape}"
        
    #     batch_dwt = []
    #     #pdb.set_trace()
    #     for i in range(image.shape[0]):  # 遍历 batch
    #         single_img = image[i]  # shape: [C,D,H,W]
    #         x_low, x_high = ptwt.wavedec3(single_img, wavelet="haar", level=level, mode='symmetric')

    #         high_tensor = []
    #         for key in high_freq_keys:
    #             if key in x_high:
    #                 high_tensor.append(x_high[key])  # shape: [C, D, H, W]
            
    #         cat_tensors = [x_low] + high_tensor  # total 8 tensors
    #         combined = torch.cat(cat_tensors, dim=0)  # shape: [8*C, D, H, W]
    #         batch_dwt.append(combined.unsqueeze(0))  # [1, 8*C, D, H, W]

    #     batch_dwt = torch.cat(batch_dwt, dim=0)  # [B, 8*C, D, H, W]
    #     #pdb.set_trace()
    #     # 归一化处理
    #     normalized = self.normalize_dwt_for_training(batch_dwt)

    #     return normalized
    def get_dwt_(self, image , level=1 , scale_factor=1.):
        high_freq_keys = ['aad', 'ada', 'add', 'daa', 'dad', 'dda', 'ddd']
        #pdb.set_trace()
        x_low , x_high = ptwt.wavedec3(image , wavelet="haar" , level=level , mode='symmetric')
        #x_low , x_high = ptwt.wavedec3(image , wavelet="haar" , level=level )
        high_tensor = []
        for key in high_freq_keys:
            if key in x_high:
                high_data = x_high[key]
                high_tensor.append(high_data)
        cat_tensors = [x_low] + high_tensor
        combined_tensor = torch.cat(cat_tensors , dim=1)
        normalized_tensor = self.normalize_dwt_for_training(combined_tensor)
        #pdb.set_trace()
        #cat_tensors = [x_low / scale_factor] + high_tensor
        #combined_tensor = torch.cat(cat_tensors , dim=1)
        #combined_tensor = combined_tensor / scale_factor
        return normalized_tensor

    def normalize_dwt_for_training(self, dwt_tensor):
        """
        将 DWT 系数归一化到 [-1, 1]，用于训练阶段。
        Args:
            dwt_tensor (torch.Tensor): [B, C, D, H, W]
        Returns:
            torch.Tensor: 归一化张量
        """
        B, C, D, H, W = dwt_tensor.shape
        normalized = torch.zeros_like(dwt_tensor)

        for c in range(C):
            channel_data = dwt_tensor[:, c, ...]
            min_val = channel_data.amin(dim=(1, 2, 3), keepdim=True)
            max_val = channel_data.amax(dim=(1, 2, 3), keepdim=True)
            range_val = torch.clamp(max_val - min_val, min=1e-6)
            normalized[:, c, ...] = 2. * (channel_data - min_val) / range_val - 1.

        return normalized
    def training_step(self, batch, batch_idx, optimizer_idx):
        # https://github.com/pytorch/pytorch/issues/37142
        # try not to fool the heuristics
        x = self.get_input(batch, self.image_key)
        
        dwt = self.get_dwt_(x , level=1 , scale_factor=3. )

        xrec, qloss, ind = self(x, return_pred_indices=True)

        rec_dwt = self.get_dwt_(xrec , level=1 , scale_factor=3. )
        

        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            dwt_gt=dwt, dwt_rec=rec_dwt ,last_layer=self.get_last_layer(), split="train")

            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        log_dict = self._validation_step(batch, batch_idx)
        with self.ema_scope():
            log_dict_ema = self._validation_step(batch, batch_idx, suffix="_ema")
        return log_dict

    def _validation_step(self, batch, batch_idx, suffix=""):
        x = self.get_input(batch, self.image_key)
        #pdb.set_trace()
        dwt = self.get_dwt_(x , level=1 , scale_factor=3. )
        xrec, qloss, ind = self(x, return_pred_indices=True)
        rec_dwt = self.get_dwt_(xrec , level=1 , scale_factor=3. )

        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0,
                                        self.global_step,
                                        dwt_gt=dwt,
                                        dwt_rec=rec_dwt,
                                        last_layer=self.get_last_layer(),
                                        split="val"+suffix)

        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1,
                                            self.global_step,
                                            last_layer=self.get_last_layer(),
                                            split="val"+suffix)
        x_norm = self.normalize_volume(x)
        xrec_norm = self.normalize_volume(xrec)
        
        #pdb.set_trace()
        # create random idx
        if batch_idx == 0:
            x_slices = self.get_center_slices(x_norm)
            xrec_slices = self.get_center_slices(xrec_norm)
            
            # 记录三个方向的对比图和指标
            for direction, (slice_gt, slice_rec) in zip(
                ['axial', 'sagittal', 'coronal'],
                zip(x_slices, xrec_slices)
            ):
                self.log_slice_comparison(slice_gt, slice_rec, direction, suffix)
            self.visualize_dwt_components(dwt , rec_dwt , batch_idx , suffix)
        total_psnr, total_ssim = self.calculate_metrics(x_norm, xrec_norm)
        
        self.val_metrics['psnr'].append(total_psnr)
        self.val_metrics['ssim'].append(total_ssim)

        rec_loss = log_dict_ae[f"val{suffix}/rec_loss"]
        self.log(f"val{suffix}/rec_loss", rec_loss,
                   prog_bar=True, logger=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log(f"val{suffix}/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=False, on_epoch=True, sync_dist=True)

        del log_dict_ae[f"val{suffix}/rec_loss"]

        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict
    def visualize_dwt_components(self, dwt_gt, dwt_rec, batch_idx, suffix=""):
        """
        可视化DWT分解的各个分量
        Args:
            dwt_gt (torch.Tensor): 真实图像的DWT分解 [B, C_combined, D, H, W]
            dwt_rec (torch.Tensor): 重建图像的DWT分解 [B, C_combined, D, H, W]
            batch_idx (int): 批次索引
            suffix (str): 日志后缀
        """
        try:
            # 标准化到[0,1]范围用于可视化
            dwt_gt = dwt_gt*3.0
            dwt_rec = dwt_rec*3.0
            dwt_gt_norm = self.normalize_dwt_for_visualization(dwt_gt)
            dwt_rec_norm = self.normalize_dwt_for_visualization(dwt_rec)
            
            # 获取原始通道数（假设原始图像是单通道）
            original_channels = dwt_gt.shape[1] // 8  # 1个低频 + 7个高频 = 8个分量
            
            # 分离各个DWT分量
            dwt_components_gt = self.separate_dwt_components(dwt_gt_norm, original_channels)
            dwt_components_rec = self.separate_dwt_components(dwt_rec_norm, original_channels)
            
            # 获取中心切片进行可视化
            center_slice_idx = dwt_gt.shape[2] // 2  # D维度的中心
            
            # 可视化每个DWT分量
            component_names = ['low_freq', 'high_aad', 'high_ada', 'high_add', 
                            'high_daa', 'high_dad', 'high_dda', 'high_ddd']
            
            for i, comp_name in enumerate(component_names):
                if i < len(dwt_components_gt):
                    # 获取当前分量的中心切片 [B, C, H, W]
                    gt_slice = dwt_components_gt[i][:, :, center_slice_idx, :, :]
                    rec_slice = dwt_components_rec[i][:, :, center_slice_idx, :, :]
                    
                    # 创建对比图 [B, C, H, 2*W]
                    comparison = torch.cat([gt_slice, rec_slice], dim=-1)
                    
                    # 记录到tensorboard
                    self.logger.experiment.add_images(
                        f'val{suffix}/DWT_{comp_name}_comparison_batch{batch_idx}',
                        comparison,
                        self.global_step,
                        dataformats='NCHW'
                    )
                    
                    # 计算并记录各分量的重建指标
                    psnr, ssim = self.calculate_metrics(gt_slice, rec_slice)
                    self.logger.experiment.add_scalar(
                        f'Metrics{suffix}/DWT_{comp_name}_PSNR',
                        psnr,
                        self.global_step
                    )
                    self.logger.experiment.add_scalar(
                        f'Metrics{suffix}/DWT_{comp_name}_SSIM',
                        ssim,
                        self.global_step
                    )
            
            # 创建DWT分量的网格可视化
            self.create_dwt_grid_visualization(dwt_components_gt, dwt_components_rec, 
                                            center_slice_idx, batch_idx, suffix)
            
        except Exception as e:
            print(f"DWT visualization failed: {e}")
    
    def separate_dwt_components(self, dwt_tensor, original_channels):
        """
        将合并的DWT张量分离为各个分量
        Args:
            dwt_tensor (torch.Tensor): 合并的DWT张量 [B, C_combined, D, H, W]
            original_channels (int): 原始图像的通道数
        Returns:
            list: 包含各个DWT分量的列表
        """
        components = []
        channel_start = 0
        
        # 分离低频分量（1个）
        low_freq = dwt_tensor[:, channel_start:channel_start+original_channels, ...]
        components.append(low_freq)
        channel_start += original_channels
        
        # 分离高频分量（7个）
        for i in range(7):
            high_freq = dwt_tensor[:, channel_start:channel_start+original_channels, ...]
            components.append(high_freq)
            channel_start += original_channels
        
        return components
    def normalize_dwt_for_visualization(self, dwt_tensor):
        """
        将DWT系数标准化到[0,1]范围用于可视化
        Args:
            dwt_tensor (torch.Tensor): DWT系数张量
        Returns:
            torch.Tensor: 标准化后的张量
        """
        # 对每个分量分别标准化
        B, C, D, H, W = dwt_tensor.shape
        normalized = torch.zeros_like(dwt_tensor)
        
        for c in range(C):
            channel_data = dwt_tensor[:, c, ...]
            min_val = channel_data.min()
            max_val = channel_data.max()
            
            # 避免除零
            if max_val > min_val:
                normalized[:, c, ...] = (channel_data - min_val) / (max_val - min_val)
            else:
                normalized[:, c, ...] = channel_data
        
        return normalized
    
    def create_dwt_grid_visualization(self, dwt_components_gt, dwt_components_rec, 
                                    center_slice_idx, batch_idx, suffix=""):
        """
        创建DWT分量的网格可视化
        Args:
            dwt_components_gt (list): 真实DWT分量列表
            dwt_components_rec (list): 重建DWT分量列表
            center_slice_idx (int): 中心切片索引
            batch_idx (int): 批次索引
            suffix (str): 日志后缀
        """
        try:
            # 创建2x4的网格布局（低频+7个高频）
            grid_rows = 2
            grid_cols = 4
            
            # 获取第一个样本的切片用于可视化
            sample_idx = 0
            
            # 准备网格图像列表
            grid_images_gt = []
            grid_images_rec = []
            
            for i in range(min(8, len(dwt_components_gt))):  # 最多8个分量
                # 获取当前分量的中心切片
                gt_slice = dwt_components_gt[i][sample_idx, 0, center_slice_idx, :, :]  # [H, W]
                rec_slice = dwt_components_rec[i][sample_idx, 0, center_slice_idx, :, :]  # [H, W]
                
                grid_images_gt.append(gt_slice.unsqueeze(0))  # 添加通道维度
                grid_images_rec.append(rec_slice.unsqueeze(0))
            
            # 填充到8个分量（如果不足）
            while len(grid_images_gt) < 8:
                dummy = torch.zeros_like(grid_images_gt[0])
                grid_images_gt.append(dummy)
                grid_images_rec.append(dummy)
            
            # 创建网格
            grid_gt = self.create_image_grid(grid_images_gt, grid_rows, grid_cols)
            grid_rec = self.create_image_grid(grid_images_rec, grid_rows, grid_cols)
            
            # 记录网格可视化
            self.logger.experiment.add_image(
                f'val{suffix}/DWT_Grid_GT_batch{batch_idx}',
                grid_gt,
                self.global_step,
                dataformats='CHW'
            )
            
            self.logger.experiment.add_image(
                f'val{suffix}/DWT_Grid_REC_batch{batch_idx}',
                grid_rec,
                self.global_step,
                dataformats='CHW'
            )
            
        except Exception as e:
            print(f"DWT grid visualization failed: {e}")  

    def create_image_grid(self, images, rows, cols):
        """
        创建图像网格
        Args:
            images (list): 图像列表，每个图像形状为[C, H, W]
            rows (int): 网格行数
            cols (int): 网格列数
        Returns:
            torch.Tensor: 网格图像 [C, H*rows, W*cols]
        """
        if len(images) == 0:
            return torch.zeros(1, 64, 64)
        
        # 获取图像尺寸
        C, H, W = images[0].shape
        
        # 创建网格
        grid = torch.zeros(C, H * rows, W * cols)
        
        for i in range(min(len(images), rows * cols)):
            row = i // cols
            col = i % cols
            
            start_h = row * H
            end_h = start_h + H
            start_w = col * W
            end_w = start_w + W
            
            grid[:, start_h:end_h, start_w:end_w] = images[i]
        
        return grid            
    def on_validation_epoch_end(self):

        avg_psnr = np.mean(self.val_metrics['psnr'])
        avg_ssim = np.mean(self.val_metrics['ssim'])
        self.log('val/avg_psnr', avg_psnr, sync_dist=True)
        self.log('val/avg_ssim', avg_ssim, sync_dist=True)
        self.logger.experiment.add_scalar('Metrics/avg_psnr', avg_psnr, self.global_step)
        self.logger.experiment.add_scalar('Metrics/avg_ssim', avg_ssim, self.global_step)
  
        # 清空累积器
        self.val_metrics = {'psnr': [], 'ssim': []}
        self.val_metrics_ema = {'psnr': [], 'ssim': []}

    def configure_optimizers(self):
        lr_d = self.learning_rate
        lr_g = self.lr_g_factor*self.learning_rate
        print("lr_d", lr_d)
        print("lr_g", lr_g)
        opt_ae = torch.optim.Adam(list(self.encoder.parameters())+
                                  list(self.decoder.parameters())+
                                  list(self.quantize.parameters())+
                                  list(self.quant_conv.parameters())+
                                  list(self.post_quant_conv.parameters()),
                                  lr=lr_g, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr_d, betas=(0.5, 0.9))

        if self.scheduler_config is not None:
            scheduler = instantiate_from_config(self.scheduler_config)

            print("Setting up LambdaLR scheduler...")
            scheduler = [
                {
                    'scheduler': LambdaLR(opt_ae, lr_lambda=scheduler.schedule),
                    'interval': 'step',
                    'frequency': 1
                },
                {
                    'scheduler': LambdaLR(opt_disc, lr_lambda=scheduler.schedule),
                    'interval': 'step',
                    'frequency': 1
                },
            ]
            return [opt_ae, opt_disc], scheduler
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.decoder.conv_out.weight
    
    def normalize_volume(self, volume):
        """将体数据标准化到[0,1]范围"""
        return (volume + 1.0) / 2.0
    
    def get_center_slices(self, volume):
        """获取三个方向的中心切片
        Args:
            volume (torch.Tensor): Shape [B, C, D, H, W]
        Returns:
            tuple: (axial, sagittal, coronal) 切片
        """
        B, C, D, H, W = volume.shape
        center_d = D // 2
        center_h = H // 2
        center_w = W // 2
        
        axial = volume[:, :, center_d, :, :]     # [B, C, H, W]
        sagittal = volume[:, :, :, :, center_w]  # [B, C, D, H]
        coronal = volume[:, :, :, center_h, :]   # [B, C, D, W]
        
        return axial, sagittal, coronal
    def tensor_to_numpy(self, tensor):
        """将tensor转换为numpy数组，并确保值域在[0,1]
        Args:
            tensor (torch.Tensor): 输入tensor [B,C,H,W] or [B,C,D,H,W]
        Returns:
            np.ndarray: numpy数组
        """
        # 确保tensor在CPU上
        tensor = tensor.detach().cpu()
        
        # 如果是batch，只取第一个样本
        if tensor.dim() == 5:  # 3D volume [B,C,D,H,W]
            tensor = tensor[0]  # [C,D,H,W]
        elif tensor.dim() == 4:  # 2D image [B,C,H,W]
            tensor = tensor[0]  # [C,H,W]
            
        # 转换为numpy并调整通道顺序
        array = tensor.numpy()
        
        # 确保值域在[0,1]之间
        array = np.clip(array, 0, 1)
        
        return array
    def log_metrics_to_tensorboard(self, psnr, ssim, direction, suffix=""):
        """记录PSNR和SSIM到Tensorboard
        Args:
            psnr (float): PSNR值
            ssim (float): SSIM值
            direction (str): 切片方向
            suffix (str): 日志后缀
        """
        # 记录到tensorboard的scalar部分
        self.logger.experiment.add_scalar(
            f'Metrics{suffix}/PSNR_{direction}',
            psnr,
            self.global_step
        )
        self.logger.experiment.add_scalar(
            f'Metrics{suffix}/SSIM_{direction}',
            ssim,
            self.global_step
        )
        
        # 同时也通过log方法记录
        self.log(f'val{suffix}/psnr_{direction}', psnr,
                on_step=False, on_epoch=True, sync_dist=True)
        self.log(f'val{suffix}/ssim_{direction}', ssim,
                on_step=False, on_epoch=True, sync_dist=True)
    def calculate_metrics(self, gt, pred):
        """计算PSNR和SSIM
        Args:
            gt (torch.Tensor): Ground truth tensor
            pred (torch.Tensor): Predicted tensor
        Returns:
            tuple: (psnr, ssim) 指标值
        """
        # 转换为numpy数组
        gt_np = self.tensor_to_numpy(gt)
        pred_np = self.tensor_to_numpy(pred)
        
        # 计算PSNR
        try:
            psnr = peak_signal_noise_ratio(
                gt_np, 
                pred_np, 
                data_range=1.0
            )
        except Exception as e:
            print(f"PSNR calculation failed: {e}")
            psnr = 0.0
        
        # 计算SSIM
        try:
            # 对于3D数据，我们计算每个切片的SSIM然后取平均
            if gt_np.ndim == 4:  # [C,D,H,W]
                ssim_vals = []
                for d in range(gt_np.shape[1]):  # 遍历深度方向
                    ssim = structural_similarity(
                        gt_np[:, d],
                        pred_np[:, d],
                        channel_axis=0,
                        data_range=1.0
                    )
                    ssim_vals.append(ssim)
                ssim = np.mean(ssim_vals)
            else:  # 2D数据 [C,H,W]
                ssim = structural_similarity(
                    gt_np,
                    pred_np,
                    channel_axis=0,
                    data_range=1.0
                )
        except Exception as e:
            print(f"SSIM calculation failed: {e}")
            ssim = 0.0
            
        return psnr, ssim   

    def log_slice_comparison(self, slice_gt, slice_rec, direction, suffix=""):
        """记录单个方向的切片对比和指标"""
        # 创建对比图
        comparison = torch.cat([slice_gt, slice_rec], dim=-1)
        
        # 记录图像
        self.logger.experiment.add_images(
            f'val{suffix}/reconstruction_{direction}',
            comparison,
            self.global_step,
            dataformats='NCHW'
        )
        
        # 计算并记录PSNR和SSIM
        psnr, ssim = self.calculate_metrics(slice_gt, slice_rec)
        
        # 记录指标
        self.log_metrics_to_tensorboard(psnr, ssim, direction, suffix)
    def eval_encode_latent_code_(self , batch):
        ori = self.get_input(batch , self.image_key).cuda()
        x = self.encoder(ori)
        h = self.quant_conv(x)

        return h , ori
    
    def eval_decode_latent_code_(self, latent_code):
        quant , _ , info = self.quantize(latent_code)
        quant = self.post_quant_conv(quant)
        rec = self.decoder(quant)

        return rec
    

    

class VQModelInterface(VQModel):
    def __init__(self, embed_dim, *args, **kwargs):
        super().__init__(embed_dim=embed_dim, *args, **kwargs)
        self.embed_dim = embed_dim

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

    def decode(self, h, force_not_quantize=False):
        # also go through quantization layer
        if not force_not_quantize:
            quant, emb_loss, info = self.quantize(h)
        else:
            quant = h
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def forward(self, input):
        quant = self.encode(input)
        dec = self.decode(quant)
        return dec
