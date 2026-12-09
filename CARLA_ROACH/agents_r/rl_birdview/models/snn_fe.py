"""Policies: abstract base class and concrete implementations."""
import sys
# sys.path.append('/home/why/ws_zhang/carla-roach')

import torch as th
import torch.nn as nn
import numpy as np

# from . import torch_util as tu
from agents_r.rl_birdview.models import torch_util as tu

from wl_code.model.snn.spiking_wrappers import SpikConv
from wl_code.model.snn.norm import get_norm
from wl_code.model.snn.neuro import get_neuro
from spikingjelly.clock_driven import functional

OBS_INT=False # True False

class tSpikeActor(nn.Module):
    def __init__(self, snn = nn.Identity(),time_steps = 4,):
        super().__init__()
        self.snn = snn
        self.time_steps = time_steps
        self.apply(self._weights_init)
    
    @staticmethod
    def _weights_init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.1)
            print(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.1)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.5, 0.01)
            nn.init.constant_(m.bias, 0)

    def forward(self, xs):
        functional.reset_net(self)
        _,_,ts = xs.shape
        assert self.time_steps==ts, f'input data ts should equal to time_steps, {self.time_steps}!={ts}'
        for t in range(self.time_steps):
            x = xs[...,t]
            y = self.snn(x)
            if t == 0:
                y_ = th.zeros(y.shape + (self.time_steps,), device=xs.device)# Add time dimension to the last dim
            y_[..., t] = y
        
        # return y_
        return th.mean(y_,dim=2)


class FESNN(nn.Module):
    '''
    Inspired by https://github.com/xtma/pytorch_car_caring
    '''

    def __init__(self, observation_space, 
                 features_dim=256, 
                 states_neurons=[256],
                 time_steps = 4,
                 norm: dict = {'type':'BN'},
                #  neuro: dict = {'type':'IF'},
                 neuro={'type':'LIFNode','v_threshold':0.5,'surrogate_function':'PseudoSpike'}
                 ):
        super().__init__()
        self.features_dim = features_dim

        n_input_channels = observation_space['birdview'].shape[0] if not OBS_INT else observation_space

        self.time_steps = time_steps

        self.snn = nn.Sequential(
            SpikConv(n_input_channels, 8, kernel_size=5, stride=2,norm=norm,neuro=neuro),
            SpikConv(8, 16, kernel_size=5, stride=2,norm=norm,neuro=neuro),
            SpikConv(16, 32, kernel_size=5, stride=2,norm=norm,neuro=neuro),
            SpikConv(32, 64, kernel_size=3, stride=2,norm=norm,neuro=neuro),
            SpikConv(64, 128, kernel_size=3, stride=2,norm=norm,neuro=neuro),
            SpikConv(128, 256, kernel_size=3, stride=1,norm=norm,neuro=neuro),
            nn.Flatten(),
        )
        # Compute shape by doing one forward pass
        with th.no_grad():
            n_flatten = self.snn(th.as_tensor(observation_space['birdview'].sample()[None]).float()).shape[1] if not OBS_INT else self.snn(th.rand((1,15,192,192)).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten+states_neurons[-1], 512), 
                                    # nn.BatchNorm1d(num_features=512),
                                    nn.LayerNorm(normalized_shape=512),
                                    get_neuro(neuro),
                                    nn.Linear(512, features_dim),
                                    # nn.BatchNorm1d(num_features=features_dim), 
                                    nn.LayerNorm(normalized_shape=features_dim),
                                    get_neuro(neuro))

        states_neurons = [observation_space['state'].shape[0]] + states_neurons if not OBS_INT else [6,256] + states_neurons
        self.state_linear = []
        for i in range(len(states_neurons)-1):
            self.state_linear.append(nn.Linear(states_neurons[i], states_neurons[i+1]))
            # self.state_linear.append(nn.BatchNorm1d(num_features=states_neurons[i+1]))
            self.state_linear.append(nn.LayerNorm(normalized_shape=states_neurons[i+1]))
            self.state_linear.append(get_neuro(neuro))
        self.state_linear = nn.Sequential(*self.state_linear)

        self.apply(self._weights_init)

    @staticmethod
    def _weights_init(m):
        if isinstance(m, nn.Conv2d):
            # nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
            # nn.init.normal_(m.weight, 0.0, 0.1)
            # print(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.1)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.01)
            nn.init.constant_(m.bias, 0)

    def forward(self, birdview, state):
        functional.reset_net(self)

        for t in range(self.time_steps):
            x1 = self.snn(birdview)
            x2 = self.state_linear(state)

            x = th.cat((x1, x2), dim=1)
            x = self.linear(x)
            if t == 0:
                x_ = th.zeros(x.shape + (self.time_steps,), device=birdview.device) # Add time dimension to the last dim
            x_[..., t] = x

            # if t == 0:
            #     x_ = th.zeros((self.time_steps,)+x.shape, device=birdview.device) # Add time dimension to the last dim
            # x_[t,...] = x
        
        return x_

def get_policy_net(neuro_param):
    last_layer_dim_pi=256
    policy_net = []
    # neuro_param = {'type':'LIFNode','v_threshold':0.5,'surrogate_function':'PseudoSpike'}
    for layer_size in [256,256]:
        policy_net.append(nn.Linear(last_layer_dim_pi, layer_size))
        policy_net.append(nn.LayerNorm(normalized_shape=layer_size))
        policy_net.append(get_neuro(neuro_param))
        last_layer_dim_pi = layer_size
    
    linear_alpha = nn.Linear(last_layer_dim_pi, 2)
    linear_beta = nn.Linear(last_layer_dim_pi, 2)

    alpha = nn.Sequential(linear_alpha, nn.Softplus())
    beta = nn.Sequential(linear_beta, nn.Softplus())

    dist = nn.ModuleList()
    dist.append(alpha)
    dist.append(beta)


    policy_head = nn.Sequential(*policy_net)
    # policy_head = tSpikeActor(nn.Sequential(*policy_net),4)
    return policy_head, dist

class XtMaSNN(nn.Module):

    def __init__(self, observation_space, 
                 features_dim=256, 
                 states_neurons=[256],
                 neuro={'type':'MyFloor','up':8., 't':32}):
        super().__init__()
        self.features_dim = features_dim

        n_input_channels = observation_space['birdview'].shape[0] if not OBS_INT else observation_space
        
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 8, kernel_size=5, stride=2),
            get_neuro(neuro),
            nn.Conv2d(8, 16, kernel_size=5, stride=2),
            get_neuro(neuro),
            nn.Conv2d(16, 32, kernel_size=5, stride=2),
            get_neuro(neuro),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),
            get_neuro(neuro),
            nn.Conv2d(64, 128, kernel_size=3, stride=2),
            get_neuro(neuro),
            nn.Conv2d(128, 256, kernel_size=3, stride=1),
            get_neuro(neuro),
            nn.Flatten(),
        )
        # Compute shape by doing one forward pass
        with th.no_grad():
            n_flatten = self.cnn(th.as_tensor(observation_space['birdview'].sample()[None]).float()).shape[1] if not OBS_INT else self.cnn(th.rand((1,15,192,192)).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten+states_neurons[-1], 512), 
                                    get_neuro(neuro),
                                    nn.Linear(512, features_dim), 
                                    get_neuro(neuro),)

        states_neurons = [observation_space['state'].shape[0]] + states_neurons if not OBS_INT else [6,256] + states_neurons
        self.state_linear = []
        for i in range(len(states_neurons)-1):
            self.state_linear.append(nn.Linear(states_neurons[i], states_neurons[i+1]))
            self.state_linear.append(get_neuro(neuro))
        self.state_linear = nn.Sequential(*self.state_linear)

        self.apply(self._weights_init)

    @staticmethod
    def _weights_init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(m.bias, 0.1)
    

    def forward(self, birdview, state):
        x = self.cnn(birdview)
        latent_state = self.state_linear(state)

        # latent_state = state.repeat(1, state.shape[1]*256)

        x = th.cat((x, latent_state), dim=1)
        x = self.linear(x)
        return x

        # self.cnn[:1](birdview).max()

if __name__ == '__main__':
    # from wl_code.model.snn.qcfs.
    # febev = FESNN(15)
    febev = XtMaSNN(15, neuro={'type':'MyFloor','up':8., 't':32})
    print(febev)
    febev.eval()
    policy_net, dist=get_policy_net(neuro_param={'type':'MyFloor','up':8., 't':32})
    print(policy_net)
    print(dist)

    # pretrain_pth = None # '/home/why/ws_zhang/carla-roach/outputs/2025-06-13/21-59-38/ckpt/ckpt_110592.pth'
    # if pretrain_pth is not None:
    #     ckpt_info = th.load(pretrain_pth)

    #     # print(ckpt_info)

    #     pretrained_net = ckpt_info['policy_state_dict']
    #     net_state = febev.state_dict()
    #     policy_state = policy_net.state_dict()
    #     # print(net_state.keys())
    #     state = {}
    #     p_state={}
    #     for k, v in pretrained_net.items():
    #         if 'features_extractor' in k:
    #             nk=k[19:]
    #             # print(k,nk,v.size() )
    #             if nk not in net_state.keys() or v.size() != net_state[nk].size():
    #                 print(f'skip weights: {k}, {nk}')
    #                 print(f'{v.size()} != {net_state[nk].size()}')
    #                 continue
    #             state[nk] = v
    #         elif 'policy_head' in k:
    #             nk=k[12:]
    #             if nk not in policy_state.keys() or v.size() != policy_state[nk].size():
    #                 print(f'skip weights: {k}, {nk}')
    #                 print(f'{v.size()} != {net_state[nk].size()}')
    #                 continue
    #             p_state[nk] = v
    #     febev.load_state_dict(state, strict=False)
    #     policy_net.load_state_dict(p_state, strict=False)


    birdview = th.rand(1,15,192,192)
    state = th.rand(1,6)

    # birdview = th.zeros(1,15,192,192)
    # state = th.zeros(1,6)

    # y= febev(birdview,state)
    # print(y.max(),y.min())
    # print(th.mean(y))
    # a = policy_net(y)
    # print(a.mean())

    # XtMaSNN(
    #   (cnn): Sequential(
    #     (0): Conv2d(15, 8, kernel_size=(5, 5), stride=(2, 2))
    #     (1): MyFloor()
    #     (2): Conv2d(8, 16, kernel_size=(5, 5), stride=(2, 2))
    #     (3): MyFloor()
    #     (4): Conv2d(16, 32, kernel_size=(5, 5), stride=(2, 2))
    #     (5): MyFloor()
    #     (6): Conv2d(32, 64, kernel_size=(3, 3), stride=(2, 2))
    #     (7): MyFloor()
    #     (8): Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 2))
    #     (9): MyFloor()
    #     (10): Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1))
    #     (11): MyFloor()
    #     (12): Flatten(start_dim=1, end_dim=-1)
    #   )
    #   (linear): Sequential(
    #     (0): Linear(in_features=1280, out_features=512, bias=True)
    #     (1): MyFloor()
    #     (2): Linear(in_features=512, out_features=256, bias=True)
    #     (3): MyFloor()
    #   )
    #   (state_linear): Sequential(
    #     (0): Linear(in_features=6, out_features=256, bias=True)
    #     (1): MyFloor()
    #     (2): Linear(in_features=256, out_features=256, bias=True)
    #     (3): MyFloor()
    #   )
    # )

    # actor(
    #   (0): Linear(in_features=256, out_features=256, bias=True)
    #   (2): MyFloor()
    #   (3): Linear(in_features=256, out_features=256, bias=True)
    #   (5): MyFloor()
    # )
    # dist(
    #   (0): Sequential(
    #     (0): Linear(in_features=256, out_features=2, bias=True)
    #     (1): Softplus(beta=1, threshold=20)
    #   )
    #   (1): Sequential(
    #     (0): Linear(in_features=256, out_features=2, bias=True)
    #     (1): Softplus(beta=1, threshold=20)
    #   )
    # )

    # birdview = th.rand(1,15,192,192)
    # state = th.rand(1,6)

    # x = XtMaSNN.cnn(birdview)
    # latent_state = XtMaSNN.state_linear(state)
    # x = th.cat((x, latent_state), dim=1)
    # x = XtMaSNN.linear(x)

    # x=actor(x)

    # a=dist[0](x)
    # b=dist[0](x)
        



