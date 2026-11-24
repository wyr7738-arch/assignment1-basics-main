import math
from typing import Callable

from git import Optional
import torch
from torch.func import grad

# x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True) 
# print(f"张量 x 的值：{x}")
# print(f"张量 x 的形状：{x.shape}")  
# print(f"张量 x 是否开启梯度追踪：{x.requires_grad}")
# w = torch.ones(3, 3)
# y = x @ w  # 写法等价于 torch.matmul(x, w)
# print(f"\n矩阵 x：{x}")
# print(f"\n矩阵 w：{w}")
# print(f"\n矩阵乘法结果 y：{y}")

# class SGD(torch.optim.Optimizer):
#     '''
#     PyTorch 中的优化器统一继承 torch.optim.Optimizer，需要实现两个方法：
#     __init__(self, params, ...): 使用基类的 init 方法保存待优化参数和默认超参；
#     step(self): 执行一次参数更新
#     '''

#     def __init__(self, params, lr = 1e-3):
#         """
#         自定义SGD优化器构造函数
#         :param params: 待优化的参数集合，可以是模型全部参数，也可以是分组参数
#         :param lr: 学习率，超参数
#         """
#         if lr < 0:
#             raise ValueError(f"Invalid learning rate: {lr}")
#         defaults = {"lr": lr}
#         super().__init__(params, defaults)

#     def step(self, closure: Optional[Callable] = None):
#         """
#         执行单步参数更新，反向传播完成 grad 计算之后调用此函数
#         :param closure: 可选的闭包函数，用于重新计算 loss 并返回 loss 值，部分优化器需要使用（我们不用）
#         :return: 如果传入 closure，返回 loss，否则返回 None
#         """
#         loss = None if closure is None else closure()
#         for group in self.param_groups: # 遍历不同的参数组: 不同组可以指定不同的超参数, 比如第一层参数用小一点的lr,最后一层用大一点的lr
#             lr = group["lr"] # group也是一个字典, 取其中的lr
#             for p in group["params"]: # 遍历该组内的每个待优化参数p
#                 if p.grad is None: # 如果梯度还没有计算出来, grad属性为None, 跳过更新
#                     continue
#                 state = self.state[p] # self.state字典: 保存每个参数对应的状态信息, 如迭代步数、动量等; state[p]获取参数p对应的状态字典
#                 t = state.get("t", 0) # 读取迭代计数t; 如果key"t"不存在, 返回默认值0
#                 grad = p.grad.data # 获取损失loss关于参数p的梯度张量
#                 p.data -= lr / math.sqrt(t + 1) * grad # 原地更新参数: 学习率随迭代步数做平方根衰减
#                 state["t"] = t + 1 # 更新状态里的迭代计数, 步数+1
#         return loss

# # 测试 SGD：对比不同学习率下 toy 损失的收敛情况
# for lr in [1e1, 1e2, 1e3]: # 1*10 1*10^2 1*10^3
#     weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
#     opt = SGD([weights], lr=lr)
#     print(f"--- lr={lr} ---")
#     for t in range(10):
#         opt.zero_grad()             # 清空上一步的梯度
#         loss = (weights**2).mean()  # 构造一个标量损失
#         loss.backward()             # 反向传播，计算梯度
#         opt.step()                  # 优化器更新参数
#         if t % 3 == 0 or t == 9:
#             print(f"  step {t:2d}: loss = {loss.item():.3e}")


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        '''
        lr: float  学习率 α
        betas: tuple[float, float]  (β1, β2)，一阶矩与二阶矩估计的衰减率
        eps: float  ε，数值稳定项，防止除零
        weight_decay: float  λ，权重衰减系数
        '''
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        # defaults 字典保存优化器的默认超参数
        defaults = {"lr":lr, "betas":betas, "eps":eps, "weight_decay":weight_decay}

        # 调用父类Optimizer的构造参数  (被优化的参数, 超参数)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        '''
        执行一次 AdamW 更新（m、v、t 均保存在 self.state[p] 中）,反向传播计算完梯度后调用：
        p ← p - lr·λ·p          # 权重衰减
        m ← β1·m + (1-β1)·g     # 更新一阶矩 m
        v ← β2·v + (1-β2)·g²    # 更新二阶矩 v
        p ← p - lr·m̂/(√v̂ + ε)   # 使用步骤 7 调节后的 m 和 v 更新参数
        '''
        # 如果提供closure, 则执行闭包获取loss, 否则loss置为None
        loss = None if closure is None else closure()

        # 遍历每一组参数 group
        for group in self.param_groups:
            # 获取本组参数使用的各种超参数
            lr = group["lr"]
            beta1,beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            # 遍历当前参数组内每一个待优化的参数p
            for p in group["params"]:
                # 如果该参数没有梯度张量, 跳过更新
                if p.grad is None:
                    continue
                state = self.state[p] # 获取参数p对应的状态字典, 保存m/v/t等状态变量
                t = state.get("t",0) # 从状态字典中获取迭代步数，初值为0
                m = state.get("m",0) # 一阶矩向量 first moment vector
                v = state.get("v",0) # 二阶矩向量 second moment vector
                grad = p.grad.data # 获取损失关于参数p的梯度张量

                t += 1 # AdamW 里面t的取值范围为1~T, 代码中的初值为0，所以加一

                # 执行AdamW单步更新
                p.data -= lr * weight_decay * p.data # AdamW的权重衰减：单独对权重做衰减

                m_t = beta1 * m + (1 - beta1) * grad # 更新一阶矩估计
                v_t = beta2 * v + (1 - beta2) ** grad # 更新二阶矩估计
                m_hat = m_t / (1 - beta1 ** t) # 用afa修正因子的分母调节一阶矩估计
                v_hat = v_t / (1 - beta2 ** t) # 用afa修正因子的分子调节二阶矩估计
                p.data -= lr * m_hat / (torch.sqrt(v_hat) + eps) # 执行梯度矩自适应更新(moment-adjusted)的权重更新

                state["t"] = t # 更新状态字典的迭代步数
                state["m"] = m_t # 保存一阶矩到最新状态
                state["v"] = v_t # 保存二阶矩到最新状态

        return loss


# 测试AdamW: 用同一个toy损失观察优化过程
weights = torch.nn.Parameter(5 * torch.randn((10,10)))
opt = AdamW([weights], lr = 1e2, weight_decay=0.01)

for t in range(20):
    opt.zero_grad() 
    loss = (weights ** 2).mean()
    loss.backward()
    opt.step()
    if t % 5 == 0 or t == 19:
        print(f"step {t:2d}: loss = {loss.item():.4f}")