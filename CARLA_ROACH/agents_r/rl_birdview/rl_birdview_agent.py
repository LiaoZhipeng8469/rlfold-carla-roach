import logging
import numpy as np
from omegaconf import OmegaConf
import wandb
import copy
import os

from carla_gym.utils.config_utils import load_entry_point

load_from_wb = False # True  False

class RlBirdviewAgent():
    def __init__(self, path_to_conf_file='config_agent.yaml'):
        self._logger = logging.getLogger(__name__)
        self._render_dict = None
        self.supervision_dict = None
        self.setup(path_to_conf_file)

    def setup(self, path_to_conf_file):
        cfg = OmegaConf.load(path_to_conf_file)

        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/outputs/2025-06-17/09-06-30/config_agent.yaml')

        # load checkpoint from wandb
        # if cfg.wb_run_path is not None:
        #     if load_from_wb:
        #         api = wandb.Api()
        #         run = api.run(cfg.wb_run_path)
        #         all_ckpts = [f for f in run.files() if 'ckpt' in f.name]
                
        #         if cfg.wb_ckpt_step is None:
        #             f = max(all_ckpts, key=lambda x: int(x.name.split('_')[1].split('.')[0]))
        #             self._logger.info(f'Resume checkpoint latest {f.name}')
        #         else:
        #             wb_ckpt_step = int(cfg.wb_ckpt_step)
        #             f = min(all_ckpts, key=lambda x: abs(int(x.name.split('_')[1].split('.')[0]) - wb_ckpt_step))
        #             self._logger.info(f'Resume checkpoint closest to step {wb_ckpt_step}: {f.name}')

        #         f.download(replace=True)
        #         run.file('config_agent.yaml').download(replace=True)
        #         cfg = OmegaConf.load('config_agent.yaml')
        #         self._ckpt = f.name
        #     else:
        #         # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/pretrained/Roach/config_agent.yaml')
        #         # OmegaConf.save(config=cfg, f='config_agent.yaml')
        #         # self._ckpt = '/home/why/ws_zhang/carla-roach/pretrained/Roach/ckpt_11833344.pth'

        #         # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/pretrained/SRoach/config_agent.yaml')
        #         # OmegaConf.save(config=cfg, f='config_agent.yaml')
        #         # self._ckpt = None

        #         # ckpt_dir = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t4/ckpt'
        #         # cfg_path = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t4/config_agent.yaml'
        #         # ckpt_dir = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t16/ckpt'
        #         # cfg_path = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t16/config_agent.yaml'
        #         # ckpt_dir = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t32/ckpt'
        #         # cfg_path = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t32/config_agent.yaml'

        #         # ckpt_dir = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t16/ckpt'
        #         # cfg_path = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t16/config_agent.yaml'
        #         # ckpt_dir = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t32/ckpt'
        #         # cfg_path = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t32/config_agent.yaml'
        #         ckpt_dir = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_bn_t32/ckpt'
        #         cfg_path = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_bn_t32/config_agent.yaml'

        #         all_ckpts = os.listdir(ckpt_dir)

        #         max_iter = max([int(x.split('_')[1].split('.')[0]) for x in all_ckpts])
        #         self._logger.info(f'Resume checkpoint latest ckpt_{max_iter}.pth')

        #         cfg = OmegaConf.load(cfg_path)
        #         self._ckpt = os.path.join(ckpt_dir,f'ckpt_{max_iter}.pth')
                
        # else:
        #     self._ckpt = None


        self._ckpt = None
        # self._ckpt = '/home/why/ws_zhang/carla-roach/wandb/offline-run-20250617_090630-s7zgdjth/files/ckpt/ckpt_1769472.pth'
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/2025-06-20/21-59-25/ckpt/ckpt_6524928.pth'
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/2025-07-11/09-22-13/ckpt/ckpt_921600.pth'
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/2025-07-16/19-03-36/ckpt/ckpt_1658880.pth'

        ''' For eval w '''
        # CNN ppo
        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/pretrained/Roach/config_agent.yaml')
        # self._ckpt = '/home/why/ws_zhang/carla-roach/pretrained/Roach/ckpt_11833344.pth'
        # ms ppo
        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/outputs/train/msppo/config_agent.yaml')
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/train/msppo/ckpt/ckpt_11390976.pth'
        # ms ppo t16
        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/outputs/train/msppo_t16/config_agent.yaml')
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t16/ckpt/ckpt_11169792.pth'
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t16/ckpt/ckpt_7188480.pth'
        # ms ppo t16
        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/outputs/train/msppo_t32/config_agent.yaml')
        # self._ckpt =         '/home/why/ws_zhang/carla-roach/outputs/train/msppo_t32/ckpt/ckpt_11943936.pth'
        # sms ppo
        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/outputs/2025-07-18/14-00-22_sms4_b256/config_agent.yaml')
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/2025-07-18/14-00-22_sms4_b256/ckpt/ckpt_221184.pth'
        # sms ppo t16
        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t16/config_agent.yaml')
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t16/ckpt/ckpt_11722752.pth'
        # # sms ppo t32
        # cfg = OmegaConf.load('/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t32/config_agent.yaml')
        # self._ckpt = '/home/why/ws_zhang/carla-roach/outputs/train/smsppo_t32/ckpt/ckpt_10616832.pth'

        cfg = OmegaConf.to_container(cfg)

        self._obs_configs = cfg['obs_configs']
        self._train_cfg = cfg['training']

        # prepare policy
        self._policy_class = load_entry_point(cfg['policy']['entry_point'])
        self._policy_kwargs = cfg['policy']['kwargs']
        if self._ckpt is None:
            self._policy = None
        else:
            self._logger.info(f'Loading wandb checkpoint: {self._ckpt}')
            self._policy, self._train_cfg['kwargs'] = self._policy_class.load(self._ckpt)
            self._policy = self._policy.eval()

        self._wrapper_class = load_entry_point(cfg['env_wrapper']['entry_point'])
        self._wrapper_kwargs = cfg['env_wrapper']['kwargs']

    def run_step(self, input_data, timestamp):
        input_data = copy.deepcopy(input_data)

        policy_input = self._wrapper_class.process_obs(input_data, self._wrapper_kwargs['input_states'], train=False)

        actions, values, log_probs, mu, sigma, features = self._policy.forward(
            policy_input, deterministic=True, clip_action=True)
        control = self._wrapper_class.process_act(actions, self._wrapper_kwargs['acc_as_action'], train=False)
        self.supervision_dict = {
            'action': np.array([control.throttle, control.steer, control.brake], dtype=np.float32),
            'value': values[0],
            'action_mu': mu[0],
            'action_sigma': sigma[0],
            'features': features[0],
            'speed': input_data['speed']['forward_speed']
        }
        self.supervision_dict = copy.deepcopy(self.supervision_dict)

        self._render_dict = {
            'timestamp': timestamp,
            'obs': policy_input,
            'im_render': input_data['birdview']['rendered'],
            'action': actions,
            'action_value': values[0],
            'action_log_probs': log_probs[0],
            'action_mu': mu[0],
            'action_sigma': sigma[0]
        }
        self._render_dict = copy.deepcopy(self._render_dict)

        return control

    def reset(self, log_file_path):
        # logger
        self._logger.handlers = []
        self._logger.propagate = False
        self._logger.setLevel(logging.DEBUG)
        fh = logging.FileHandler(log_file_path, mode='w')
        fh.setLevel(logging.DEBUG)
        self._logger.addHandler(fh)

    def learn(self, env, total_timesteps, callback, seed):
        if self._policy is None:
            self._policy = self._policy_class(env.observation_space, env.action_space, **self._policy_kwargs)

        # init ppo model
        model_class = load_entry_point(self._train_cfg['entry_point'])
        model = model_class(self._policy, env, **self._train_cfg['kwargs'])
        model.learn(total_timesteps, callback=callback, seed=seed)

    def render(self, reward_debug, terminal_debug):
        '''
        test render, used in benchmark.py
        '''
        self._render_dict['reward_debug'] = reward_debug
        self._render_dict['terminal_debug'] = terminal_debug

        return self._wrapper_class.im_render(self._render_dict)

    @property
    def obs_configs(self):
        return self._obs_configs
