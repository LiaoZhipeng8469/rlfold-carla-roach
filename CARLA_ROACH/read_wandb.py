import wandb
import os
os.environ["WANDB_MODE"] = "offline"

# 指定本地运行路径
run_path = "/home/why/ws_zhang/carla-roach/outputs/2025-06-15_ann/07-46-47/wandb/offline-run-20250615_074647-i4pkq1m3/run-i4pkq1m3"  # 替换为实际路径
run = wandb.Api().run_from_path(run_path)

# 读取数据（同上）
history = run.history()

print(history)