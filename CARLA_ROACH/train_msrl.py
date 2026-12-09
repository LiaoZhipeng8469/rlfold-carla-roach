import sys
# sys.path.append()
import os
# os.environ["CUDA_VISIBLE_DEVICES"]=""

import gym
from pathlib import Path
import wandb
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CallbackList

from agents_r.rl_birdview.utils.wandb_callback import WandbCallback

from carla_gym.utils import config_utils
from utils import server_utils

import os
os.environ["WANDB_MODE"] = "offline"

log = logging.getLogger(__name__)

# wandb.init(
#     entity="zhangcj13-syou",      # 确保用户名正确
#     project="train_srl_experts",   # 确保项目名正确
#     # id="q09q1c7f",               # 仅在恢复已有 Run 时需要
#     # resume="allow"               # 允许恢复
# )

@hydra.main(config_path='config', config_name='train_msrl')
def main(cfg: DictConfig):
    # wandb.init(
    #     entity="zhangcj13-syou",      # 确保用户名正确
    #     project="train_msrl_experts",   # 确保项目名正确
    #     # id="q09q1c7f",               # 仅在恢复已有 Run 时需要
    #     # resume="allow"               # 允许恢复

    #     # id="s7zgdjth",               # 仅在恢复已有 Run 时需要
    #     # resume="allow"               # 允许恢复

    #     # offline-run-20250617_090630-s7zgdjth

    #     # id="s7zgdjth",          # 上一步获取的运行ID
    #     # resume="must",          # 强制恢复（必须存在该ID的运行）
    #     # dir="/home/why/ws_zhang/carla-roach/outputs/2025-06-17/09-06-30/wandb/offline-run-20250617_090630-s7zgdjth"  # 指定离线目录
    # )

    if cfg.kill_running:
        server_utils.kill_carla()
    set_random_seed(cfg.seed, using_cuda=True)

    # return

    # start carla servers
    server_manager = server_utils.CarlaServerManager(cfg.carla_sh_path, configs=cfg.train_envs)
    server_manager.start()

    # prepare agent
    agent_name = cfg.actors[cfg.ev_id].agent

    last_checkpoint_path = Path(hydra.utils.get_original_cwd()) / 'outputs' / 'checkpoint.txt'
    if last_checkpoint_path.exists():
        with open(last_checkpoint_path, 'r') as f:
            cfg.agent[agent_name].wb_run_path = f.read()
    
    OmegaConf.save(config=cfg.agent[agent_name], f='config_agent.yaml')
    
    # single agent
    AgentClass = config_utils.load_entry_point(cfg.agent[agent_name].entry_point)
    agent = AgentClass('config_agent.yaml')
    cfg_agent = OmegaConf.load('config_agent.yaml')

    print('---------------',AgentClass)

    obs_configs = {cfg.ev_id: OmegaConf.to_container(cfg_agent.obs_configs)}
    reward_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].reward)}
    terminal_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].terminal)}

    # env wrapper
    EnvWrapper = config_utils.load_entry_point(cfg_agent.env_wrapper.entry_point)
    wrapper_kargs = cfg_agent.env_wrapper.kwargs

    config_utils.check_h5_maps(cfg.train_envs, obs_configs, cfg.carla_sh_path)

    def env_maker(config):
        log.info(f'making port {config["port"]}')
        env = gym.make(config['env_id'], obs_configs=obs_configs, reward_configs=reward_configs,
                       terminal_configs=terminal_configs, host='localhost', port=config['port'],
                       seed=cfg.seed, no_rendering=True, **config['env_configs'])
        env = EnvWrapper(env, **wrapper_kargs)
        return env

    if cfg.dummy or len(server_manager.env_configs) == 1:
        env = DummyVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
    else:
        env = SubprocVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])

    # wandb init
    wb_callback = WandbCallback(cfg, env)
    callback = CallbackList([wb_callback])

    # save wandb run path to file such that bash file can find it
    with open(last_checkpoint_path, 'w') as f:
        f.write(wandb.run.path)

    agent.learn(env, total_timesteps=int(cfg.total_timesteps), callback=callback, seed=cfg.seed)

    server_manager.stop()


if __name__ == '__main__':

    # print("程序名：",sys.argv[0])
    # print("param: ",sys.argv[1])

    # sys.argv.append('--scenarios=leaderboard/data/scenarios/all_towns_traffic_scenarios_no256.json')

    flag= [True,False][0]
    if flag:    
        comms=[ 'agent.ppo.wb_run_path=null',
                'wb_project=train_msrl_experts',
                'wb_name=roach',
                'agent/ppo/policy=FEMS_beat',
                'agent.ppo.training.kwargs.explore_coef=0.05',
                'carla_sh_path=/home/why/ws_zhang/carla09101/CarlaUE4.sh',
                # 'carla_sh_path=/home/why/ws_zhang/carla_garage/carla/CarlaUE4.sh'
                'hydra.run.dir=/home/why/ws_zhang/carla-roach/outputs/train/msppo_t32',
                
                ]
        for com in comms:
            sys.argv.append(com)

        # sen='town05_00'
        # os.environ["ROUTES"]='leaderboard/data/routes_for_open_loop_training/routes_{}.xml'.format(sen)
        # os.environ["SAVE_PATH"]='dataset/{}'.format(sen)
        # print(sys.argv)

    # print(sys.argv)
    main()
    # log.info("train_rl.py DONE!")

    # import subprocess
    # try:
    #     subprocess.check_output(["ffmpeg", "-version"])
    #     print("FFmpeg 已安装并可用")
    # except Exception as e:
    #     print("FFmpeg 未找到:", e)

    '''
    pip install wandb==0.10.12 -i https://pypi.tuna.tsinghua.edu.cn/simple
    pip install gym=0.17.2 https://pypi.tuna.tsinghua.edu.cn/simple


     0   N/A  N/A         4135681      C   python                                 7438MiB |
|    0   N/A  N/A         4135844    C+G   ...Linux/CarlaUE4-Linux-Shipping       1451MiB |
|    0   N/A  N/A         4135853    C+G   ...Linux/CarlaUE4-Linux-Shipping       1173MiB |
|    0   N/A  N/A         4135862    C+G   ...Linux/CarlaUE4-Linux-Shipping       1257MiB |
|    0   N/A  N/A         4135871    C+G   ...Linux/CarlaUE4-Linux-Shipping       1196MiB |
|    0   N/A  N/A         4135879    C+G   ...Linux/CarlaUE4-Linux-Shipping       1229MiB

    '''
