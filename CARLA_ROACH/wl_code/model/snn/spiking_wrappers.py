import sys
sys.path.append('/home/why/ws_zhang/carla-roach')

import warnings
from typing import List, Optional
import torch
from torch.nn import functional as F
import torch.nn as nn

# from detection.utils.torch_utils import fuse_conv_and_bn,fuse_scale2conv
# from detection.utils.quantity import SymmetryQ_Para

from wl_code.model.snn.norm import get_norm
from wl_code.model.snn.neuro import get_neuro
import copy

import spconv.pytorch as spconv

class SpikConv(nn.Module):
    """Standard Convolutional Block"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        dilation: int = 1,
        bias: bool = False,
        norm: dict = {'type':'BN'},
        neuro: dict = {'type':'IF'},
    ) -> None:
        super().__init__()

        if padding is None:
            padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        self.norm = get_norm(norm, num_features=out_channels)
        self.act = get_neuro(neuro)
        # self
    
    # def fuse(self,):
    #     if self.norm:
    #         self.conv = fuse_conv_and_bn(self.conv,self.norm)
    #         self.norm = None
          
    # def quantify(self,**kwargs):
    #     if self.norm:
    #         self.fuse()
        
    #     weight_value=self.conv.weight
    #     bias_value=self.conv.bias
    #     thresh = self.act.v_threshold
    #     # if  self.conv.in_channels==3:
    #     #     weight_value*=255
    #     Q_value = SymmetryQ_Para(weight_value, bias_value, thresh=thresh,**kwargs)

    #     # self.i_conv=copy.deepcopy(self.conv)
    #     # self.i_act=copy.deepcopy(self.act)

    #     self.conv.weight.copy_(Q_value['weight'])
    #     self.conv.bias.copy_(Q_value['bias'])
    #     self.act.v_threshold = Q_value['vth']
    #     self.act.v_scale= Q_value['S']   
    #     # self.act.register_memory('v_scale',Q_value['S'])
    #     self.scale = Q_value['S']        
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x0 = copy.deepcopy(x)
        

        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        x = self.act(x)

        # if hasattr(self,'i_conv'):
        #     x0 = self.i_conv(x0)
        #     x0 = self.i_act(x0)

        #     diff = torch.abs(x-x0)
        #     print(torch.sum(diff))
        
        return x


class NonSpikConv(SpikConv):
    """Standard Convolutional Block"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        dilation: int = 1,
        bias: bool = False,
        norm: dict = {'type':'None'},
        neuro: dict = {'type':'NonSpikeIF'},
    ) -> None:
        super(NonSpikConv,self).__init__(in_channels,out_channels,kernel_size,stride,padding,groups,dilation,bias,norm,neuro)
    
    # def quantify(self,**kwargs):
    #     self.conv = fuse_scale2conv(self.conv,1.0)

    #     weight_value=self.conv.weight
    #     bias_value=self.conv.bias
    #     thresh = self.act.v_threshold
    #     Q_value = SymmetryQ_Para(weight_value, bias_value, thresh=thresh,**kwargs)

    #     self.conv.weight.copy_(Q_value['weight'])
    #     self.conv.bias.copy_(Q_value['bias'])
    #     self.act.v_threshold = Q_value['vth']
    #     self.act.v_scale= Q_value['S'] 
    #     # self.act.register_memory('v_scale',Q_value['S'])
    #     self.scale = Q_value['S']    
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x=SpikConv.forward(self,x)
        if hasattr(self,'scale'):
            x=x*self.scale
        return x


class SparseSpikConv(nn.Module):
    """Standard Convolutional Block"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        dilation: int = 1,
        bias: bool = False,
        norm: dict = {'type':'BN1d'},
        neuro: dict = {'type':'Multispike'}, 
        # neuro: dict = {'type':'MyFloor', 'up':6, 't':64},
        neuro_local:str = 'post',
    ) -> None:
        super().__init__()

        assert neuro_local in ['pre','post'], f'neuro_local should be pre or post...'

        if padding is None:
            padding = kernel_size // 2

        self.conv = spconv.SparseSequential()

        norm_layer = get_norm(norm, num_features=out_channels) if norm is not None else None #nn.Identity(),
        neuro_layer = get_neuro(neuro)  if neuro is not None else None 

        if neuro_local== 'pre' and neuro_layer is not None:
            self.conv.add(neuro_layer)

        self.conv.add(spconv.SparseConv2d(in_channels=in_channels,
                                        out_channels=out_channels,
                                        kernel_size=kernel_size,
                                        stride=stride,
                                        padding=padding,
                                        dilation=dilation,
                                        groups=groups,
                                        bias=bias,))
        if norm_layer is not None:
            self.conv.add(norm_layer)
        
        if neuro_local== 'post' and neuro_layer is not None:
            self.conv.add(neuro_layer)
           
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        x = self.conv(x)

        return x

if __name__ == "__main__":
    print(torch.cuda.is_available())  # 输出应为 True
    print(torch.__version__)

    features = torch.randn(100, 3).cuda()  # [N, C]

    indices = torch.cat([
        torch.zeros(100, 1),  # batch_idx=0（单张图片）
        torch.randint(0, 256, (100, 2)),  # y, x ∈ [0, 255]
    ], dim=1).int().cuda()  # [N, 3]

    spatial_shape = [256, 256]  # 2D 图像尺寸 (H, W)
    batch_size = 1  # 单张图片

    # 构建 SparseConvTensor
    sparse_tensor = spconv.SparseConvTensor(
        features, indices, spatial_shape, batch_size
    )

    m1 = SparseSpikConv( in_channels=3, out_channels=16, kernel_size=3).cuda()
    m2 = SparseSpikConv( in_channels=16, out_channels=32, kernel_size=3).cuda()

    y=m1(sparse_tensor)
    y=m2(y)

    print('finish', y.features)

    # pip install torch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 -i https://pypi.tuna.tsinghua.edu.cn/simple