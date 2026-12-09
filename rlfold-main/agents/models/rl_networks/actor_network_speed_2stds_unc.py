import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torch.optim as optimzer

from utilities.networks import weights_init
from utilities.distributions import ContDist, SafeTruncatedNormal
from spikingjelly.activation_based import neuron, functional, layer, surrogate

class NonSpikingLIFNode(neuron.LIFNode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def single_step_forward(self, x: torch.Tensor):
        self.v_float_to_tensor(x)
        # self.neuronal_charge(x)
        if self.training:
            self.neuronal_charge(x)
        else:
            if self.v_reset is None:
                if self.decay_input:
                    self.v = self.neuronal_charge_decay_input_reset0(x, self.v, self.tau)
                else:
                    self.v = self.neuronal_charge_no_decay_input_reset0(x, self.v, self.tau)

            else:
                if self.decay_input:
                    self.v = self.neuronal_charge_decay_input(x, self.v, self.v_reset, self.tau)
                else:
                    self.v = self.neuronal_charge_no_decay_input(x, self.v, self.v_reset, self.tau)

class ActorNetwork(nn.Module):
    def __init__(self, state_size, fc_dims, lr, weight_decay, device, checkpoint_dir, log_sig_min=-20, log_sig_max=2, epsilon=1e-6):
        super(ActorNetwork, self).__init__()
        
        self.device = device
        self.checkpoint_file = f"{checkpoint_dir}/weights/actor_network_speed.pt"
        self.checkpoint_optimizer = f"{checkpoint_dir}/weights/optimizers/actor_network_speed.pt"
        self.log_sig_min = log_sig_min
        self.log_sig_max = log_sig_max
        self.epsilon = epsilon
        self.min_std = 0.1
        
        self.base = nn.Sequential(
            nn.Linear(state_size, fc_dims),
            nn.LayerNorm(fc_dims),
            nn.ReLU(),
            nn.Linear(fc_dims, fc_dims),
            nn.LayerNorm(fc_dims),
            nn.ReLU())
        
        self.mean_linear = nn.Linear(fc_dims, 1)
        self.log_std_linear_rl = nn.Linear(fc_dims, 1)
        self.std_linear_sl = nn.Linear(fc_dims, 1)
        
        self.apply(weights_init)
        
        self.optimizer = optimzer.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        self.to(self.device)

        
    def forward(self, state):
        x = self.base(state)
        mean = torch.tanh(self.mean_linear(x))
        log_std_rl = self.log_std_linear_rl(x)
        log_std_rl = torch.clamp(log_std_rl, min=self.log_sig_min, max=self.log_sig_max)
        std_sl = self.std_linear_sl(x)

        
        return mean, log_std_rl, std_sl
    
    def sample(self, state):
        mean, log_std, _ = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample() # reparameterization trick (mean + std * N(0,1)).
        action = torch.tanh(x_t) # convert action into [-1,1].
        
        log_prob = normal.log_prob(x_t)
        
        # enforcing action bound. 
        log_prob -= torch.log((1 - action.pow(2)) + self.epsilon)
        log_prob = log_prob.sum(1, keepdim=True)
       
        
        return action, log_prob, mean, std

    def get_dist(self, state):
        mean, _, std = self.forward(state)
        std = 2 * torch.sigmoid(std / 2) + self.min_std
        
        dist = SafeTruncatedNormal(mean, std, -1, 1)
        dist = ContDist(torch.distributions.independent.Independent(dist, 1))
        
        return dist
        
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)
        torch.save(self.optimizer.state_dict(), self.checkpoint_optimizer)
    
    def load_checkpoint(self):
        net_state=torch.load(self.checkpoint_file, map_location=self.device)
        sf_state=self.state_dict()
        state={}
        for k,v in net_state.items():
            if k in sf_state.keys():
                state[k]=v
        self.load_state_dict(state)
        # self.load_state_dict(torch.load(self.checkpoint_file, map_location=self.device))
        self.optimizer.load_state_dict(torch.load(self.checkpoint_optimizer, map_location=self.device))
        

class SpikeActorNetwork(ActorNetwork):
    def __init__(self, state_size, fc_dims, lr, weight_decay, device, checkpoint_dir, log_sig_min=-20, log_sig_max=2,
                 epsilon=1e-6, T=4):
        super(ActorNetwork, self).__init__()

        self.device = device
        self.checkpoint_file = f"{checkpoint_dir}/weights/spike_actor_network_speed.pt"
        self.checkpoint_optimizer = f"{checkpoint_dir}/weights/optimizers/spike_actor_network_speed.pt"
        self.log_sig_min = log_sig_min
        self.log_sig_max = log_sig_max
        self.epsilon = epsilon
        self.min_std = 0.1
        self.T = T

        self.base = nn.Sequential(
            nn.Linear(state_size, fc_dims),
            nn.LayerNorm(fc_dims),
            neuron.LIFNode(),
            nn.Linear(fc_dims, fc_dims),
            nn.LayerNorm(fc_dims),
            NonSpikingLIFNode(tau=2.0))

        self.mean_linear = nn.Linear(fc_dims, 1)
        self.log_std_linear_rl = nn.Linear(fc_dims, 1)
        self.std_linear_sl = nn.Linear(fc_dims, 1)

        self.apply(weights_init)

        self.optimizer = optimzer.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        self.to(self.device)

    def forward(self, state):
        functional.reset_net(self.base)
        for _ in range(self.T):
            self.base(state)
        x = self.base[-1].v
        mean = torch.tanh(self.mean_linear(x))  # mean \in [-1, 1]
        log_std_rl = self.log_std_linear_rl(x)
        log_std_rl = torch.clamp(log_std_rl, min=self.log_sig_min, max=self.log_sig_max)
        std_sl = self.std_linear_sl(x)

        return mean, log_std_rl, std_sl
        
