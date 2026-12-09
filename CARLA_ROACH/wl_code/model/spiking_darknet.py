import torch
import torch.nn as nn
from torch.nn import functional as F

from typing import Optional, Callable

from wl_code.model.snn.spiking_wrappers import  SpikConv
from spikingjelly.clock_driven import surrogate

def _initialize_weights(module):
    """Initialize the weights of convolutional, batch normalization, and linear layers"""

    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='leaky_relu')
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, 0, 0.01)
        nn.init.constant_(module.bias, 0)

class SpikingDarkNet7(nn.Module):
    def __init__(self, num_classes: int = 1000, init_weight: bool = True,  extract_features:bool =True, neuro={'type':'IF'}) -> None:
        super().__init__()

        if init_weight:
            self.apply(_initialize_weights)

        self.layer1 = nn.Sequential(
            SpikConv(in_channels=3, out_channels=16, kernel_size=3,neuro=neuro),
            nn.MaxPool2d(kernel_size=2, stride=2),
            SpikConv(in_channels=16, out_channels=32, kernel_size=3,neuro=neuro),
            nn.MaxPool2d(kernel_size=2, stride=2),
            SpikConv(in_channels=32, out_channels=64, kernel_size=3,neuro=neuro),)

        self.layer2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            SpikConv(in_channels=64, out_channels=128, kernel_size=3,neuro=neuro),)
        
        self.layer3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            SpikConv(in_channels=128, out_channels=256, kernel_size=3,neuro=neuro),
        )

        self.layer4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            SpikConv(in_channels=256, out_channels=512, kernel_size=3,neuro=neuro),
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.MaxPool2d(kernel_size=2, stride=1),
            SpikConv(in_channels=512, out_channels=1024, kernel_size=3,neuro=neuro),
        )
        
        self.extract_features = extract_features if type(extract_features)==list else ['layer1', 'layer2', 'layer3', 'layer4']

        self.fmap_c = [{'layer1':64, 'layer2':128, 'layer3':256, 'layer4':1024}[l] for l in self.extract_features]
        self.stride = [{'layer1':4, 'layer2':8, 'layer3':16, 'layer4':32}[l] for l in self.extract_features]  

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_layers = [] 
        for name in ['layer1', 'layer2', 'layer3', 'layer4']:
            if not hasattr(self, name):
                continue
            layer = getattr(self, name)
            x = layer(x)
            if name in self.extract_features:
                out_layers.append(x)
        return out_layers 


def spiking_darknet7(num_classes: int = 1000, init_weight: bool = True,extract_features:bool =True,neuro={'type':'IF'}) -> SpikingDarkNet7:
    return SpikingDarkNet7(num_classes=num_classes, init_weight=init_weight,extract_features=extract_features,neuro=neuro)


class SpikingDarknetWrapper(nn.Module):

    def __init__(self,
                darknet = 'spiking_darknet7',
                num_classes: int = 1000,
                init_weight: bool = True,
                extract_features:bool =True,
                out_conv = False,
                neuro={'type':'IF'},
                cfg=None):
        super(SpikingDarknetWrapper, self).__init__()
        self.cfg = cfg

        self.model = eval(darknet)(num_classes, init_weight, extract_features,neuro)

        self.out = None
        if out_conv:
            out_channel = 512
            for chan in reversed(self.in_channels):
                if chan < 0: continue
                out_channel = chan
                break
            self.out = nn.Conv2d(self.model.fmap_c[-1], cfg.featuremap_out_channel,kernel_size=1, stride=1, bias=False)

    def forward(self, x):
        x = self.model(x)
        if self.out:
            x[-1] = self.out(x[-1])
        return x


# if __name__ == '__main__':


#     net = DarknetWrapper()
#     x=torch.rand((1,3,64,64))
#     y=net(x)
#     print(y)