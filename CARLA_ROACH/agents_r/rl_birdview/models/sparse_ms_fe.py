"""Policies: abstract base class and concrete implementations."""
import sys
sys.path.append('/home/why/ws_zhang/carla-roach')

import torch as th
import torch.nn as nn
import numpy as np

import spconv.pytorch as spconv
# from . import torch_util as tu
from agents_r.rl_birdview.models import torch_util as tu

from agents_r.rl_birdview.models.distributions import BetaDistribution

from wl_code.model.snn.spiking_wrappers import SpikConv, SparseSpikConv
from wl_code.model.snn.norm import get_norm
from wl_code.model.snn.neuro import get_neuro

from spikingjelly.clock_driven import functional

OBS_INT=False # True False

class FESparseMS(nn.Module):

    def __init__(self, observation_space, 
                 features_dim=256, 
                 states_neurons=[256],
                 time_steps = 4,
                 norm: dict = {'type':'BN1d'},
                #  neuro: dict = {'type':'IF'},
                 neuro={'type':'Multispike'}
                 ):
        super().__init__()
        assert th.cuda.is_available(), f'need torch cuda for sparse conv'
        self.features_dim = features_dim

        self.n_input_channels = observation_space['birdview'].shape[0] if not OBS_INT else observation_space
        
        self.wh = observation_space['birdview'].shape[1] if not OBS_INT else 192

        self.time_steps = time_steps

        self.sparsems = nn.Sequential(
            SparseSpikConv(self.n_input_channels, 8, kernel_size=5, stride=2,norm=norm,neuro=neuro),
            SparseSpikConv(8, 16, kernel_size=5, stride=2,norm=norm,neuro=neuro),
            SparseSpikConv(16, 32, kernel_size=5, stride=2,norm=norm,neuro=neuro),
            SparseSpikConv(32, 64, kernel_size=3, stride=2,norm=norm,neuro=neuro),
            SparseSpikConv(64, 128, kernel_size=3, stride=2,norm=norm,neuro=neuro),
            SparseSpikConv(128, 256, kernel_size=3, stride=1,norm=norm,neuro=neuro),
        )
        
        # Compute shape by doing one forward pass
        self.f_shape = self.compute_shape()
        self.flatten = nn.Flatten()

        n_flatten = self.f_shape[0]*self.f_shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten+states_neurons[-1], 512), 
                                    get_neuro(neuro),
                                    nn.Linear(512, features_dim),
                                    get_neuro(neuro))

        states_neurons = [observation_space['state'].shape[0]] + states_neurons if not OBS_INT else [6,256] + states_neurons
        self.state_linear = []
        for i in range(len(states_neurons)-1):
            self.state_linear.append(nn.Linear(states_neurons[i], states_neurons[i+1]))
            self.state_linear.append(get_neuro(neuro))
        self.state_linear = nn.Sequential(*self.state_linear)

        self.apply(self._weights_init)
            
    def compute_shape(self,):
        features = th.randn(100, self.n_input_channels).cuda()  # [N, C]

        indices = th.cat([
            th.zeros(100, 1),  
            th.randint(0, self.wh, (100, 2)),  
        ], dim=1).int().cuda() 

        spatial_shape = [self.wh, self.wh]  
        batch_size = 1

        sparse_tensor = spconv.SparseConvTensor(
            features, indices, spatial_shape, batch_size
        )
        self.cuda()
        with th.no_grad():
            y=self.sparsems(sparse_tensor)
            # y=self.flt(y.features)

        shape=y.features.shape
        return (shape[0],shape[1])
        
    @staticmethod
    def _weights_init(m):  
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, spconv.SparseConv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    
    def dense_to_sparse(self,dense_tensor):
        # dense_tensor=th.cat([dense_tensor,dense_tensor], dim=0)
        bs,c,h,w = dense_tensor.shape

        with th.no_grad():
            all_features =[]
            all_indices =[]
            for batch_idx in range(bs):
                batch_data = dense_tensor[batch_idx]
                mask = th.any(batch_data != 0, dim=0)
                indices = th.nonzero(mask) 

                features = batch_data[:,mask]
                features = features.permute(1,0)

                batch_indices = th.full((indices.shape[0], 1), batch_idx).to(dense_tensor.device)  # [N, 1]
                indices = th.cat([batch_indices, indices], dim=1)  # [N, 3] (batch, h, w)
                
                # 添加到全局列表
                all_features.append(features)
                all_indices.append(indices)
            
            features = th.cat(all_features, dim=0)  # [总点数, 15]
            indices = th.cat(all_indices, dim=0).int()  # [总点数, 3] (必须转为 int)

            spatial_shape = [h, w]  # 输入图像的空间尺寸

            sparse_tensor = spconv.SparseConvTensor(
                features=features,      
                indices=indices,        
                spatial_shape=spatial_shape,
                batch_size=bs
            )
        
        return sparse_tensor



    def forward(self, birdview, state):
        bs = birdview.shape[0]

        sparse_birdview = self.dense_to_sparse(birdview)

        sparse_x1 = self.sparsems(sparse_birdview)

        # x1 = sparse_x1.features.view(bs, self.f_shape[0], self.f_shape[1])
        x1 = sparse_x1.dense()
        x1 = self.flatten(x1)

        x2 = self.state_linear(state)

        x = th.cat((x1, x2), dim=1)
        x = self.linear(x)
        
        return x


class XtMaSparseSNN(nn.Module):

    def __init__(self, observation_space, 
                 features_dim=256, 
                 states_neurons=[256],
                 neuro={'type':'MyFloor','up':8., 't':32}
                 ):
        super().__init__()
        assert th.cuda.is_available(), f'need torch cuda for sparse conv'
        self.features_dim = features_dim

        self.n_input_channels = observation_space['birdview'].shape[0] if not OBS_INT else observation_space
        
        self.wh = observation_space['birdview'].shape[1] if not OBS_INT else 192

        # self.cnn = spconv.SparseSequential(
        #     spconv.SparseConv2d(self.n_input_channels, 8, kernel_size=5, stride=2),
        #     get_neuro(neuro),
        #     spconv.SparseConv2d(8, 16, kernel_size=5, stride=2),
        #     get_neuro(neuro),
        #     spconv.SparseConv2d(16, 32, kernel_size=5, stride=2),
        #     get_neuro(neuro),
        #     spconv.SparseConv2d(32, 64, kernel_size=3, stride=2),
        #     get_neuro(neuro),
        #     spconv.SparseConv2d(64, 128, kernel_size=3, stride=2),
        #     get_neuro(neuro),
        #     spconv.SparseConv2d(128, 256, kernel_size=3, stride=1),
        #     get_neuro(neuro),
        # )

        self.cnn = spconv.SparseSequential(
            spconv.SparseConv2d(self.n_input_channels, 8, kernel_size=5, stride=2),
            nn.BatchNorm1d(8),
            get_neuro(neuro),
            spconv.SparseConv2d(8, 16, kernel_size=5, stride=2),
            nn.BatchNorm1d(16),
            get_neuro(neuro),
            spconv.SparseConv2d(16, 32, kernel_size=5, stride=2),
            nn.BatchNorm1d(32),
            get_neuro(neuro),
            spconv.SparseConv2d(32, 64, kernel_size=3, stride=2),
            nn.BatchNorm1d(64),
            get_neuro(neuro),
            spconv.SparseConv2d(64, 128, kernel_size=3, stride=2),
            nn.BatchNorm1d(128),
            get_neuro(neuro),
            spconv.SparseConv2d(128, 256, kernel_size=3, stride=1),
            nn.BatchNorm1d(256),
            get_neuro(neuro),
        )
        
        # Compute shape by doing one forward pass
        self.f_shape = self.compute_shape()
        self.flatten = nn.Flatten()

        n_flatten = self.f_shape[0]*self.f_shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten+states_neurons[-1], 512), 
                                    get_neuro(neuro),
                                    nn.Linear(512, features_dim),
                                    get_neuro(neuro))

        states_neurons = [observation_space['state'].shape[0]] + states_neurons if not OBS_INT else [6,256] + states_neurons
        self.state_linear = []
        for i in range(len(states_neurons)-1):
            self.state_linear.append(nn.Linear(states_neurons[i], states_neurons[i+1]))
            self.state_linear.append(get_neuro(neuro))
        self.state_linear = nn.Sequential(*self.state_linear)

        self.apply(self._weights_init)
            
    def compute_shape(self,):
        features = th.randn(100, self.n_input_channels).cuda()  # [N, C]

        indices = th.cat([
            th.zeros(100, 1),  
            th.randint(0, self.wh, (100, 2)),  
        ], dim=1).int().cuda() 

        spatial_shape = [self.wh, self.wh]  
        batch_size = 1

        sparse_tensor = spconv.SparseConvTensor(
            features, indices, spatial_shape, batch_size
        )
        self.cuda()
        with th.no_grad():
            y=self.cnn(sparse_tensor)
            # y=self.flt(y.features)

        shape=y.features.shape
        return (shape[0],shape[1])
        
    @staticmethod
    def _weights_init(m):  
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, spconv.SparseConv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    
    def dense_to_sparse(self,dense_tensor):
        # dense_tensor=th.cat([dense_tensor,dense_tensor], dim=0)
        bs,c,h,w = dense_tensor.shape

        with th.no_grad():
            all_features =[]
            all_indices =[]
            for batch_idx in range(bs):
                batch_data = dense_tensor[batch_idx]
                mask = th.any(batch_data != 0, dim=0)
                indices = th.nonzero(mask) 

                features = batch_data[:,mask]
                features = features.permute(1,0)

                batch_indices = th.full((indices.shape[0], 1), batch_idx).to(dense_tensor.device)  # [N, 1]
                indices = th.cat([batch_indices, indices], dim=1)  # [N, 3] (batch, h, w)
                
                # 添加到全局列表
                all_features.append(features)
                all_indices.append(indices)
            
            features = th.cat(all_features, dim=0)  # [总点数, 15]
            indices = th.cat(all_indices, dim=0).int()  # [总点数, 3] (必须转为 int)

            spatial_shape = [h, w]  # 输入图像的空间尺寸

            sparse_tensor = spconv.SparseConvTensor(
                features=features,      
                indices=indices,        
                spatial_shape=spatial_shape,
                batch_size=bs
            )
        
        return sparse_tensor

    def forward(self, birdview, state):
        sparse_birdview = self.dense_to_sparse(birdview)

        sparse_x1 = self.cnn(sparse_birdview)

        x1 = sparse_x1.dense()
        x1 = self.flatten(x1)

        x2 = self.state_linear(state)

        x = th.cat((x1, x2), dim=1)
        x = self.linear(x)
        
        return x




class tMSActor(nn.Module):
    def __init__(self, snn = nn.Identity(),):
        super().__init__()
        self.snn = snn
        self.apply(self._weights_init)
    
    @staticmethod
    def _weights_init(m):
        if isinstance(m, nn.Conv2d):
            # nn.init.normal_(m.weight, 0.0, 0.1)
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
            # print(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.1)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.01)
            nn.init.constant_(m.bias, 0)

    def forward(self, xs):
        y = self.snn(xs)
        return y

def get_policy_net(neuro = {'type':'Multispike'}):
    last_layer_dim_pi=256
    policy_net = []
    
    for layer_size in [256,256]:
        policy_net.append(nn.Linear(last_layer_dim_pi, layer_size))
        policy_net.append(get_neuro(neuro))
        last_layer_dim_pi = layer_size

    policy_head = nn.Sequential(*policy_net)
    policy_head = tMSActor(nn.Sequential(*policy_net))
    return policy_head

if __name__ == '__main__':
    neuro_param = [{'type':'Multispike'},{'type':'MyFloor', 'up':4., 't':16}][1]
    # febev = FESparseMS(15,neuro = neuro_param,).cuda()
    febev = XtMaSparseSNN(15,neuro = neuro_param,).cuda()
    febev.eval()

    print(febev)

    policy_net=get_policy_net(neuro=neuro_param).cuda()
    
    action_dist=BetaDistribution()
    dist_mu, dist_sigma = action_dist.proba_distribution_net(256)
    dist_mu.cuda()
    dist_sigma.cuda()

    pretrain_pth = [None, '/home/why/ws_zhang/carla-roach/outputs/2025-07-09/21-10-00/ckpt/ckpt_1990170.pth'][0]
    if pretrain_pth is not None:
        ckpt_info = th.load(pretrain_pth)
        # print(ckpt_info)
        pretrained_net = ckpt_info['policy_state_dict']
        net_state = febev.state_dict()
        policy_state = policy_net.state_dict()
        dmu_state = dist_mu.state_dict()
        dsigma_state = dist_sigma.state_dict()
        # print(net_state.keys())
        state = {}
        p_state={}
        dm_state={}
        ds_state={}
        for k, v in pretrained_net.items():
            if 'features_extractor' in k:
                nk=k[19:]
                # print(k,nk,v.size() )
                if nk not in net_state.keys() or v.size() != net_state[nk].size():
                    print(f'skip weights: {k}, {nk}')
                    print(f'{v.size()} != {net_state[nk].size()}')
                    continue
                state[nk] = v
            elif 'policy_head' in k:
                nk=k[12:]
                if nk not in policy_state.keys() or v.size() != policy_state[nk].size():
                    print(f'skip weights: {k}, {nk}')
                    print(f'{v.size()} != {net_state[nk].size()}')
                    continue
                p_state[nk] = v
            elif 'dist_mu' in k:
                nk=k[8:]
                if nk not in dmu_state.keys() or v.size() != dmu_state[nk].size():
                    print(f'skip weights: {k}, {nk}')
                    print(f'{v.size()} != {dmu_state[nk].size()}')
                    continue
                dm_state[nk] = v
            elif 'dist_sigma' in k:
                nk=k[11:]
                if nk not in dsigma_state.keys() or v.size() != dsigma_state[nk].size():
                    print(f'skip weights: {k}, {nk}')
                    print(f'{v.size()} != {dsigma_state[nk].size()}')
                    continue
                ds_state[nk] = v
        febev.load_state_dict(state, strict=False)
        policy_net.load_state_dict(p_state, strict=False)
        dist_mu.load_state_dict(dm_state, strict=False)
        dist_sigma.load_state_dict(ds_state, strict=False)
    

    birdview = th.rand(1,15,192,192).cuda()
    state = th.rand(1,6).cuda()

    # birdview = th.zeros(1,15,192,192)
    # state = th.zeros(1,6)

    y= febev(birdview,state)

    # print(y.shape, th.mean(y))
    latent_pi = policy_net(y)

    mu = dist_mu(latent_pi)
    sigma = dist_sigma(latent_pi)

    print(f'mu:{mu}, sigma:{sigma}')



        



