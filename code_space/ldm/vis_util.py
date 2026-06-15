import torch 
import torch.nn as nn
import numpy as np
import os


class _LazyPyplot:
    def __getattr__(self, name):
        import matplotlib.pyplot as _plt
        return getattr(_plt, name)


plt = _LazyPyplot()


def make_axes_locatable(*args, **kwargs):
    from mpl_toolkits.axes_grid1 import make_axes_locatable as _make_axes_locatable
    return _make_axes_locatable(*args, **kwargs)
def visualize_batch_channel(feature_maps, channel_idx=0, title="Channel Across Batch"):
    """Visualize a specific channel across all samples in the batch"""
    if isinstance(feature_maps, torch.Tensor):
        feature_maps = feature_maps.detach().cpu().numpy()
    
    batch_size = feature_maps.shape[0]
    
    plt.figure(figsize=(15, 5))
    plt.suptitle(title, fontsize=16)
    
    for i in range(batch_size):
        plt.subplot(1, batch_size, i + 1)
        feature = feature_maps[i, channel_idx]
        feature = (feature - feature.min()) / (feature.max() - feature.min() + 1e-8)
        plt.imshow(feature, cmap='viridis')
        plt.title(f'Sample {i+1}')
        plt.axis('off')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
def visualize_feature_maps(feature_maps, title, max_features=16):
    """
    Visualize feature maps from the model.
    
    Args:
        feature_maps (torch.Tensor): Feature maps to visualize
        title (str): Title for the visualization
        max_features (int): Maximum number of features to display
    """
    # Move tensor to CPU and convert to numpy
    if isinstance(feature_maps, torch.Tensor):
        feature_maps = feature_maps.detach().cpu().numpy()
    
    # Get feature dimensions
    if len(feature_maps.shape) == 4:  # [batch, channel, height, width]
        # Take the first sample from batch
        feature_maps = feature_maps[0]
    
    num_features = min(feature_maps.shape[0], max_features)
    
    # Calculate grid size
    grid_size = int(np.ceil(np.sqrt(num_features)))
    
    # Create figure
    plt.figure(figsize=(15, 15))
    plt.suptitle(title, fontsize=16)
    
    # Plot each feature map
    for i in range(num_features):
        plt.subplot(grid_size, grid_size, i + 1)
        
        # Normalize feature map for better visualization
        feature = feature_maps[i]
        feature = (feature - feature.min()) / (feature.max() - feature.min() + 1e-8)
        
        plt.imshow(feature, cmap='viridis')
        plt.title(f'Feature {i+1}')
        plt.axis('off')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
def visualize_3d_tensor(tensor, output_dir, name, max_slices=8, cmap='viridis', norm=True):
    """
    可视化3D张量的中间切片
    
    Args:
        tensor: 形状为[B, C, D, H, W]或[C, D, H, W]的张量
        output_dir: 输出目录
        name: 特征名称
        max_slices: 最多显示的切片数
        cmap: 颜色映射
        norm: 是否标准化到[0,1]
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 将tensor转换为numpy
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    
    # 处理batch维度
    if tensor.ndim == 5:  # [B, C, D, H, W]
        tensor = tensor[0]  # 只取第一个样本
    
    C, D, H, W = tensor.shape
    
    # 确定要可视化的切片
    if D <= max_slices:
        slices_to_vis = list(range(D))
    else:
        # 均匀选择切片
        step = D // max_slices
        slices_to_vis = list(range(0, D, step))
        if D - 1 not in slices_to_vis:
            slices_to_vis.append(D - 1)
    
    # 为每个通道创建一个子图
    for c in range(min(C, 4)):  # 最多显示前4个通道
        plt.figure(figsize=(15, 8))
        plt.suptitle(f"{name} - 通道 {c}", fontsize=16)
        
        for i, slice_idx in enumerate(slices_to_vis):
            ax = plt.subplot(2, (len(slices_to_vis) + 1) // 2, i + 1)
            
            # 获取当前切片
            slice_data = tensor[c, slice_idx]
            
            if norm:
                # 标准化到[0,1]
                vmin, vmax = slice_data.min(), slice_data.max()
                if vmax > vmin:  # 避免除零错误
                    slice_data = (slice_data - vmin) / (vmax - vmin)
            
            # 显示切片
            im = ax.imshow(slice_data, cmap=cmap)
            ax.set_title(f"切片 {slice_idx}/{D-1}")
            ax.axis('off')
            
            # 添加颜色条
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(os.path.join(output_dir, f"{name}_channel{c}.png"), dpi=200)
        plt.close()

def visualize_orthogonal_views(tensor, output_dir, name, cmap='viridis', norm=True):
    """
    可视化3D张量的三个正交视图（轴向、矢状位、冠状位）
    
    Args:
        tensor: 形状为[B, C, D, H, W]或[C, D, H, W]的张量
        output_dir: 输出目录
        name: 特征名称
        cmap: 颜色映射
        norm: 是否标准化到[0,1]
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 将tensor转换为numpy
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    
    # 处理batch维度
    if tensor.ndim == 5:  # [B, C, D, H, W]
        tensor = tensor[0]  # 只取第一个样本
    
    C, D, H, W = tensor.shape
    
    # 为每个通道创建一个正交视图
    for c in range(min(C, 4)):  # 最多显示前4个通道
        plt.figure(figsize=(15, 5))
        plt.suptitle(f"{name} - 通道 {c} 的正交视图", fontsize=16)
        
        # 获取中间切片
        axial = tensor[c, D//2, :, :]      # 轴向 (H, W)
        sagittal = tensor[c, :, H//2, :]   # 矢状位 (D, W)
        coronal = tensor[c, :, :, W//2]    # 冠状位 (D, H)
        
        views = [axial, sagittal, coronal]
        titles = ["轴向 (H-W)", "矢状位 (D-W)", "冠状位 (D-H)"]
        
        for i, (view, title) in enumerate(zip(views, titles)):
            ax = plt.subplot(1, 3, i + 1)
            
            if norm:
                # 标准化到[0,1]
                vmin, vmax = view.min(), view.max()
                if vmax > vmin:  # 避免除零错误
                    view = (view - vmin) / (vmax - vmin)
            
            # 显示切片
            im = ax.imshow(view, cmap=cmap)
            ax.set_title(title)
            ax.axis('off')
            
            # 添加颜色条
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(os.path.join(output_dir, f"{name}_ortho_channel{c}.png"), dpi=200)
        plt.close()
