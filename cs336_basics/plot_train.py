import wandb
import pandas as pd
import matplotlib.pyplot as plt

# 1. 指向你刚才跑完的离线目录（注意替换为你最新的目录名）
run_dir = r"E:\02-开发项目\assignment1-basics-main\wandb\offline-run-20261123_153855-ds0zadga"

print("正在从 WandB 离线文件中读取数据...")
# 2. 使用 WandB 的本地 API 直接读取 .wandb 文件
api = wandb.Api()
run = api.run(run_dir)

# 3. 将历史记录提取为 pandas DataFrame
history = run.history()

# 看看提取到了什么列
print("提取到的数据列:", history.columns.tolist())

# 4. 画图
plt.figure(figsize=(10, 5))

# 画 Train Loss
if 'train_loss' in history.columns:
    # 去除 NaN 值（因为 val_loss 每 50 步才有一个值，其他步都是 NaN）
    train_df = history[['_step', 'train_loss']].dropna()
    plt.plot(train_df['_step'], train_df['train_loss'], label='Train Loss', color='#1f77b4', alpha=0.8)

# 画 Val Loss
if 'val_loss' in history.columns:
    val_df = history[['_step', 'val_loss']].dropna()
    plt.plot(val_df['_step'], val_df['val_loss'], label='Val Loss', color='#ff7f0e', linestyle='--', marker='o')

plt.xlabel('Iteration Steps')
plt.ylabel('Loss')
plt.title('Training & Validation Loss (from Offline WandB)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# 保存图片并显示
plt.savefig("wandb_offline_plot.png", dpi=150)
print("图表已保存为 wandb_offline_plot.png")
plt.show()