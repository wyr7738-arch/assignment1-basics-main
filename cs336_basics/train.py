import argparse
import os
import sys
import time
import wandb
import numpy as np
import torch
from wandb.env import DATA_DIR
from wandb.util import to_native_slash_path

from cs336_basics.model import AdamW, TransformerLM, cross_entropy, get_batch, gradient_clipping, learning_rate_schedule, save_checkpoint
from tests.conftest import d_model



"""
[关于日志] train_llm使用的是wandb(Weights & Biases)--一个在线实验看板:
wandb.init(project="cs336-assignment1")   = 打开一个网页版的实验记录本
wandb.log({"train_loss":1.23})            = print("train_loss = 1.23"),外加把数值画成曲线存进看板
wandb.finish()                            = 关闭记录本

运行示例：
python train.py --total_iters 200 --batch_size 8 # 覆盖部分超参数做对比实验
"""
os.environ["WANDB_MODE"] = "offline"  # 强制开启离线模式

# 把本目录加进搜索路径
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# 默认数据路径: 项目根目录下的data/
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__),  "..", "data"))

# 单步训练：把一次参数更新封装起来（内部的前向、损失、反向、裁剪、更新在前面几节都实现过了）
def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    max_l2_norm: float = 1.0,
    scaler: torch.amp.GradScaler = None,
) -> float:
    '''
    执行一步训练, 返回本步的损失值(标量)

    model: torch.nn.Module  语言模型
    optimizer: torch.optim.Optimizer  优化器
    x: (batch_size, context_length)  输入 token ID，需为 long 类型
    y: (batch_size, context_length)  目标 token ID，即 x 整体右移一格
    lr: float  本步使用的学习率（由余弦调度给出）
    max_l2_norm: float  M，梯度裁剪允许的最大 ℓ2 范数
    return: float  本步的损失值（标量）
    '''
    optimizer.param_groups[0]["lr"] = lr # 余弦调度给出的学习率, 必须在step之前写进去

    # 混合精度上下文
    with torch.autocast(device_type="cuda" if "cuda" in str(x.device) else "cpu", dtype=torch.bfloat16, enabled=scaler is not None):
        logits = model(x)   # 前向传播(B,m,vocab_size)
        loss = cross_entropy(logits, y)   #得到交叉熵损失，一个标量损失

    optimizer.zero_grad()    # 清空上一步的梯度

    # 根据是否使用 scaler 决定反向传播方式
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer) # 👈 梯度裁剪前必须先 unscale
        gradient_clipping(model.parameters(), max_l2_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()          # 反向传播计算梯度
        gradient_clipping(model.parameters(), max_l2_norm) # 梯度裁剪
        optimizer.step()     # 更新参数

    return loss.item()
    



# 训练循环：反复调用 train_step
def train_llm(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_data: np.ndarray,
    val_data: np.ndarray,
    args,
    scaler: torch.amp.GradScaler = None
) -> None:
    '''
    训练循环: 反复调用train_step, 并按间隔做验证、保存检查点与记录日志
    model / optimizer: 模型与优化器
    train_data / val_data: np.ndarray  token ID 数组，建议用 np.load(路径, mmap_mode='r') 打开
    args: 超参集合，建议用 argparse 以命令行参数的形式接收
    '''
    # wandb.init:开启一次“实验运行”(run)，网页端会新建一个同名项目页面来承接它
    # project/name 决定它出现在哪个项目的哪一行
    # config=Vars(args)把全部命令行超参一起存档，之后可在网页端按超参筛选、排序、对比不同run
    # 返回的run 是这次运行的句柄:run.log写数据、run.id可在网页端定位到这次运行
    # mode 默认 online:日志实时上传到_wandb 云端(需要能联网且已经 wandb login)
    # 想只在本地留一份，就在命令前加WANDB_MODE=offline，之后可用 wandb sync 补传
    run = wandb.init(project="easy-llm", name=args.run_name, config=vars(args), mode=args.wandb_mode)
    os.makedirs(args.save_dir, exist_ok=True) # args.save_dir 已在main()里拼成[根目录/数据集/实验名]

    start_time = time.time()

    for i in range(1, args.total_iters + 1):
        model.train()  # 切换到训练模式(启用dropout等)

        # 1. 取一批训练数据，并按余弦调度算出本步学习率
        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)
        lr = learning_rate_schedule(i, args.max_lr, args.min_lr,
                                    args.warmup_iters, args.cosine_cycle_iters)

        # 2. 单步训练：前向 → 损失 → 反向 → 裁剪 → 更新
        loss = train_step(model, optimizer, x.long(), y.long(),lr=lr, max_l2_norm=args.max_l2_norm, scaler=scaler)

        # 3.同一步的训练/验证指标放进同一条记录, 避免 W&B 横轴错位
        metrics = {"train_loss": loss, "lr": lr}

        # # 3.记录训练指标
        # #   wandb.log({"iter":i, "train_loss":loss, "lr":lr, "wall_time":time.time() - start_time})
        # #   上一行等于下面的print  只不过wandb只是额外把数值画成曲线存进网页端看板
        # print(f"iter {i:5d} train_loss={loss:.4f} lr={lr:.6f} wall_time={time.time() - start_time:.1f}s")

        # 4. 定期在验证集上评估: torch.no_grad() 下不建图, 也不更新参数
        if i % args.val_interval == 0:
            model.eval() # 切换到评估模式(关闭dropout等)
            with torch.no_grad():
                with torch.autocast(device_type="cuda" if "cuda" in str(args.device) else "cpu", dtype=torch.bfloat16, enabled=scaler is not None):
                    val_x, val_y = get_batch(val_data, args.batch_size, args.context_length, args.device)
                    val_loss = cross_entropy(model(val_x.long()), val_y.long()).item()
            # wandb.log({"iter": i,"val_loss": val_loss})
            metrics["val_loss"] = val_loss
            print(f"iter {i:5d} train_loss ={loss:.4f} val_loss ={val_loss:.4f}")

        metrics["wall_time"] = time.time() - start_time

        # run.log: 把dict追加到这条run的时间线上，网页端会自动画出一条曲线
        #   功能上近似print(metrics), 额外多了"持久化+自动绘图+跨run对比"
        #   strp=i 显式指定横轴为迭代数；不传的话wandb会自己维护一个自增步数
        run.log(metrics, step=i)

        # 5.定期保存检查点(最后一步一定保存)
        #   文件名只留迭代步数: 数据集与实验名已经体现在目录上面, 不用再挤进文件名里
        if i % args.save_interval == 0 or i == args.total_iters:
            checkpoint_path = os.path.join(args.save_dir, f"iter{i:06d}.pt")
            save_checkpoint(model, optimizer, i, checkpoint_path)
            print(f"iter {i:5d}  已保存检查点 -> {checkpoint_path}")

    # run.finish: 结束本次运行, 把缓冲区里还没上传的数据刷到服务器
    #   脚本正常退出时 wandb 会自动收尾, 显式的写上能让异常中断时也尽量保住已记录的曲线
    run.finish()

# ------------------------------------------------------------ 超参与入口
def parse_args():
    parser = argparse.ArgumentParser(description="训练一个 Transformer 语言模型")

    parser.add_argument("--run_name", type=str, default="default_run", help="Name of the wandb run")
    parser.add_argument("--wandb_mode", type=str, default="offline", help="WandB mode (online/offline)")
    # 数据
    parser.add_argument("--train_data_path", type=str, default=os.path.join(DATA_DIR, "tiny_train.npy"))
    parser.add_argument("--val_data_path", type=str, default=os.path.join(DATA_DIR, "tiny_valid.npy"))

    # 优化器超参
    parser.add_argument("--max_lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)

    # 训练超参
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--total_iters", type=int, default=5000)
    parser.add_argument("--warmup_iters", type=int, default=500)
    parser.add_argument("--cosine_cycle_iters", type=int, default=5000)
    parser.add_argument("--max_l2_norm", type=float, default=1.0)
    parser.add_argument("--val_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--save_path", type=str, default="checkpoint.pt")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # 模型超参
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    return parser.parse_args()

    

def main():
    args = parse_args()

    # 在这里拼装 save_dir 并赋值给 args
    # 比如保存到当前目录下的 checkpoints 文件夹中，并以实验名命名
    args.save_dir = os.path.join("checkpoints", args.run_name)
    # mmap_mode="r": 以内存映射方式打开, 不会一次性把整个数据集读进内存
    train_data = np.load(args.train_data_path, mmap_mode="r")
    val_data = np.load(args.val_data_path, mmap_mode="r")
    print(f"训练集 {train_data.shape}, 验证集 {val_data.shape}, 设备 {args.device}")

    # d_ff取8/3 * d_model 后向上取整到64的整数倍(SwiGLU FFN的惯例)
    d_ff = int(args.d_model * 8/ 3 + 63) // 64 * 64

    model = TransformerLM(
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=d_ff,
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        rope_theta=args.rope_theta,
    ).to(args.device)

    optimizer = AdamW(
        model.parameters(),
        args.max_lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay
    )

    # 开启混和精度
    scaler = torch.amp.GradScaler("cuda") if "cuda" in args.device else None

    # 调用时传入scaler
    train_llm(model, optimizer, train_data, val_data, args, scaler=scaler)

if __name__ == "__main__":
    main()