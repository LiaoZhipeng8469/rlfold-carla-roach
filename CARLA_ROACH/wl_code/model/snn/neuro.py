import inspect
import six
from spikingjelly.clock_driven import surrogate
import torch
# from . import surrogate
from spikingjelly.clock_driven.neuron import BaseNode,IFNode,LIFNode
from typing import Callable
from .qcfs.modules import MyFloor
import torch.nn as nn

# THRESH = 0.5  # neuronal threshold
LENS = 0.5  # hyper-parameters of approximate function
DECAY = 0.5  # 0.2 # decay constants
class pseudo_spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # ctx.save_for_backward(input, alpha)
        ctx.save_for_backward(input)
        return surrogate.heaviside(input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        # temp = abs(input) < ctx.alpha
        temp = abs(input) < LENS
        # res= grad_input * temp.float()
        # print("temp: ",temp.float(),"restult: ",res)
        return grad_input * temp.float()


class PseudoSpike(surrogate.SurrogateFunctionBase):
    def __init__(self, alpha=0.5, spiking=True):
        super().__init__(alpha, spiking)

    @staticmethod
    def spiking_function(x, alpha):
        return pseudo_spike.apply(x)

    @staticmethod
    def primitive_function(x: torch.Tensor, alpha):
        # mask0 = (x > (1.0 / alpha)).to(x)
        # mask1 = (x.abs() <= (1.0 / alpha)).to(x)

        # return mask0 + mask1 * (-(alpha ** 2) / 2 * x.square() * x.sign() + alpha * x + 0.5)
        return x

def is_str(x):
    """Whether the input is an string instance."""
    return isinstance(x, six.string_types)

surrogate_dict={
    'Sigmoid':surrogate.Sigmoid(),
    'Atan':surrogate.ATan(),
    'Erf':surrogate.Erf(),
    'PiecewiseLeakyReLU':surrogate.PiecewiseLeakyReLU(),
    'PiecewiseQuadratic':surrogate.PiecewiseQuadratic(),
    'SoftSign':surrogate.soft_sign(),
    'PiecewiseExp':surrogate.PiecewiseExp(),
    'PseudoSpike': PseudoSpike()
}

class ndLIFNode(LIFNode):
    def neuronal_charge(self, x: torch.Tensor):
        self.v = self.v + (self.v_reset - self.v) / self.tau + x
        
class NonSpikeIFNode(IFNode):
    def __init__(self, v_threshold: float = 1., v_reset: float = 0.,
                 surrogate_function: Callable = surrogate.Sigmoid(), detach_reset: bool = False):
        super().__init__(v_threshold, v_reset, surrogate_function, detach_reset)

    def forward(self, x: torch.Tensor):
        self.neuronal_charge(x)
        self.neuronal_fire()
        # self.neuronal_reset()
        return self.v


class ReLUX(torch.nn.Module):
    def __init__(self, thre=4):
        super(ReLUX, self).__init__()
        self.thre = thre

    def forward(self, input):
        return torch.clamp(input, 0, self.thre)

relu4 = ReLUX(thre=4)

# class multispike(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, input, lens=4):
#         ctx.save_for_backward(input)
#         ctx.lens = lens
#         return torch.floor(relu4(input) + 0.5)

#     @staticmethod
#     def backward(ctx, grad_output):
#         input, = ctx.saved_tensors
#         grad_input = grad_output.clone()
#         temp1 = 0 < input
#         temp2 = input < ctx.lens
#         return grad_input * temp1.float() * temp2.float(), None
    
# class Multispike(torch.nn.Module):
#     def __init__(self, lens=4, spike=multispike):
#         super().__init__()
#         self.lens = lens
#         self.spike = spike

#     def forward(self, inputs):
#         return self.spike.apply(inputs)

class GradFloor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        return input.floor()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

QCFSfloor = GradFloor.apply

class QCFS(nn.Module):
    def __init__(self, up=8., t=8):
        super().__init__()
        self.up = nn.Parameter(torch.tensor([float(up)]), requires_grad=True)
        self.t = t

    def forward(self, x):
        x = x / self.up
        x = QCFSfloor(x*self.t+0.5)/self.t
        x = torch.clamp(x, 0, 1)
        x = x * self.up
        return x
    
    def __repr__(self):
        return f"QCFS(UP={self.up}, T={self.t})"  

class Quant(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, i, min_value, max_value):
        ctx.min = min_value
        ctx.max = max_value
        ctx.save_for_backward(i)
        return torch.round(torch.clamp(i, min=min_value, max=max_value))

    @staticmethod
    @torch.cuda.amp.custom_fwd
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        i, = ctx.saved_tensors
        grad_input[i < ctx.min] = 0
        grad_input[i > ctx.max] = 0
        return grad_input, None, None
    
class MultiSpike(torch.nn.Module):
    def __init__(
        self,
        min_value=0,
        max_value=4,
        Norm=None,
        ):
        super().__init__()
        if Norm == None:
            self.Norm = max_value
        else:
            self.Norm = Norm
        self.min_value = min_value
        self.max_value = max_value
    
    @staticmethod
    def spike_function(x, min_value, max_value):
        return Quant.apply(x, min_value, max_value)
        
    def __repr__(self):
        return f"MultiSpike(Max_Value={self.max_value}, Min_Value={self.min_value}, Norm={self.Norm})"     

    def forward(self, x): # B C H W
        return self.spike_function(x, min_value=self.min_value, max_value=self.max_value) / (self.Norm)



def get_neuro(param):
    assert isinstance(param, dict) and 'type' in param
    args = param.copy()
    obj_type = args.pop('type') 

    if 'surrogate_function' in args:
        if args['surrogate_function'] in surrogate_dict.keys():
            args['surrogate_function']=surrogate_dict[args['surrogate_function']]
        else:
            args['surrogate_function']=surrogate.Sigmoid()
    
    if obj_type=='Sigmoid':
        return nn.Sigmoid()
    elif obj_type=='Tanh':
        return nn.Tanh()
    elif obj_type=='ReLU':
        return nn.ReLU()
    elif obj_type=='Softplus':
        return nn.Softplus()
    else:
        return  globals()[obj_type](**args)


