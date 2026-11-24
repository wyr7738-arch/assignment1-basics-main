import math
from turtle import forward
import torch.nn.functional as F
from einops import rearrange
from numpy import angle
import torch.nn as nn
import torch
from git import Optional
from typing import Callable, Iterable
import numpy as np
from torch.optim import Optimizer

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__() # 初始化父类
        '''
        in_features: 输入特征维度
        out_features: 输出特征维度
        '''
        self.in_features = in_features
        self.out_features = out_features

        # 构造参数 Weight
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )

        # 方差 σ² = 2 / (d_in + d_out)
        # 标准差 σ = sqrt(2 / (d_in + d_out))
        std = math.sqrt(2.0 / (in_features + out_features))
        
        # 初始化权重(截断正态分布初始化)
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3.0*std, b=3.0*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 前向传播：y = x @ W^T
        # 因为 PyTorch 默认 x 是 (..., in_features)，W 是 (out_features, in_features)
        # 所以必须把 W 转置成 (in_features, out_features) 才能做矩阵乘法
        return x @ self.weight.T

class Embedding(nn.Module):
    # num_beddings:词表大小 embedding_dim:嵌入向量维度
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        # 初始化嵌入矩阵，参数为（词表大小，嵌入维度）
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )

        # 初始化：均值0，标准差1，截断[-3,3]
        nn.init.trunc_normal_(self.weight, mean=0, std=1.0, a=-3.0, b=3.0)

    def forward(self, tokens_ids: torch.Tensor)->torch.Tensor:
        # 前向传播：使用高级索引直接查表
        # token_ids 的形状是 (...)，返回的张量形状是 (..., embedding_dim)
        return self.weight[tokens_ids]

# 均方根层归一化
class RMSNorm(nn.Module):
    """
    d_model:模型的隐藏维度（嵌入向量维度）  eps:用于数值稳定的epsilon
    """
    def __init__(self, d_model: int, eps: float=1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        # 构造一维的增益向量g, 可学习缩放参数，初始化为全1
        self.weight = nn.Parameter(
            torch.ones(d_model, device=device, dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        # 执行rmsnorm操作
        # x 的 shape 是 (..., d_model)，所以我们在最后一维（dim=-1）求平方和的均值
        x_squared_mean = x.square().sum(dim=-1, keepdim=True) / self.d_model
        rms = torch.sqrt(x_squared_mean + self.eps)
        result = (x / rms) * self.weight

        return result.to(in_dtype)

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff=None, device=None, dtype=None):
        super().__init__()
        '''
        d_model: 模型隐藏层/词向量的维度
        d_ff: 前馈网络中间层维度
        '''
        self.d_model = d_model

        # 计算d_ff
        if d_ff is None:
            target_d_ff = int(8*d_model/3)
            # 为了保证硬件效率（Tensor Core 喜欢 64 的倍数），向上取整到 64 的倍数
            d_ff = math.ceil(target_d_ff / 64) * 64

        self.d_ff = d_ff

        # 定义三个线性层，w1,w2,w3,没有bias
        # w1,w3:d_ff*d_model（升维）   w2:d_model*d_ff（降维）
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        FFN(x) = W2(SiLU(W1*x) ⊙ W3*x)
        ⊙表示逐元素相乘
        x: (batch_size,seq_len,d_model)
        return: (batch_size,seq_len,d_model)
        '''
        # 第一步：W1(x) 过 SiLU 激活函数
        w1_out = self.w1(x)
        gate = w1_out * torch.sigmoid(w1_out)
        # 第二步：W3(x)
        w3_out = self.w3(x)
        # 第三步：门控相乘 (逐元素)，然后再过 W2
        return self.w2(gate * w3_out)

class RotaryPositionalEmbedding(nn.Module):
    # theta:RoPE的θ值  d_k:查询向量(query)与键向量(key)的维度  max_seq_len:将输入的最大序列长度
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # 1. 计算频率 (k 从 0 到 d_k/2 - 1)
        # 注意：讲义公式里是 2k/d，所以这里生成 0, 2, 4... 然后除以 d_k
        freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))

        # 2. 生成位置索引 t = [0, 1, 2, ..., max_seq_len-1]
        t = torch.arange(max_seq_len, device=device).float()

        # 3. 计算外积得到角度矩阵，形状 (max_seq_len, d_k / 2)
        angles = torch.outer(t, freqs)

        # 4. 预计算 cos 和 sin，并注册为 buffer
        # persistent=False 意味着它们不会被存进 state_dict 里（节省硬盘和加载时间）
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_position: torch.Tensor) -> torch.Tensor:
        # x 形状: (..., seq_len, d_k)
        # token_positions 形状: (..., seq_len)
        
        # 1. 利用 token_positions 去缓存里取出对应的 cos 和 sin
        # 形状变为 (..., seq_len, d_k / 2)
        cos = self.cos_cached[token_position]
        sin = self.sin_cached[token_position]
        # 如果 token_position 没有 batch 维度，且 x 有 batch 维度

        # # 2. 极其关键的广播技巧：插入一个长度为 1 的维度
        # # 将 cos 和 sin 变成 (..., seq_len, 1, d_k / 2)
        # cos = cos.unsqueeze(-2)
        # sin = sin.unsqueeze(-2)

        # 3. 把 x 拆成偶数位和奇数位
        # x 形状 (..., seq_len, d_k) -> 拆分后形状 (..., seq_len, d_k / 2)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        # 4. 应用旋转公式（这里会自动触发广播）
        # cos/sin 的 (..., seq_len, 1, d_k/2) 会与 x 的 (..., seq_len, d_k/2) 完美对齐
        out_even = x_even * cos - x_odd * sin
        out_odd = x_odd * cos + x_even * sin

        # 5. 将结果拼接回原形状 (..., seq_len, d_k)
        # stack 后形状为 (..., seq_len, d_k / 2, 2)，flatten 最后一维变回 d_k
        out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)

        return out

def softmax(v: torch.Tensor, dim: int) -> torch.Tensor:
    """
    对张量 x 沿着 dim 维度执行 Softmax 操作。
    使用减去最大值的技巧来防止数值溢出。
    """
    # keepdim=True 保证形状兼容，方便后续广播相减
    max_val = torch.max(v, dim=dim, keepdim=True).values
    v_shifted = v - max_val
    # 计算指数
    exp_v = torch.exp(v_shifted)
    # 求和并归一化
    sum_exp = torch.sum(exp_v, dim=dim, keepdim=True)

    return exp_v / sum_exp

def scaled_dot_product_attention(
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None=None
) -> torch.Tensor:
    """
    Q: (batch_size, ..., seq_len, d_k)
    K: (batch_size, ..., seq_len, d_k)
    V: (batch_size, ..., seq_len, d_v)
    mask: (seq_len, seq_len) 布尔矩阵，True 代表可以看，False 代表不能看
    """
    # 获取最后一维的大小
    d_k = Q.shape[-1]
    # 1. 计算 Q * K^T : 相似度
    # 使用 einsum 自动处理前面的任意 batch 维度，只对最后一个 d_k 维进行求和
    # 结果 scores 形状: (batch_size, ..., seq_len, seq_len)
    scores = torch.einsum("...qd,...kd->...qk", Q, K)

    # 2. 缩放：防止内机过大导致softmax梯度消失
    scores = scores / math.sqrt(d_k)

    # 3. 处理 Mask
    if mask is not None:
        # PyTorch 广播机制：mask (seq_len, seq_len) 会自动广播到 (batch_size, ..., seq_len, seq_len)
        # 将 False 的位置填入负无穷大 (-inf)
        # 注意：这里用 -1e9 或者 float('-inf') 都可以
        scores = scores.masked_fill(mask==False, float("-inf"))

    # 4. Softmax 得到注意力权重
    # 在最后一个维度（seq_len 维度）进行 softmax
    # 这里直接复用你之前手写的 softmax 函数，或者用 torch.softmax
    # 因为前面加了 -inf，e^(-inf) = 0，所以 mask 掉的词权重绝对为 0
    attn_weight = softmax(scores, dim=-1)

    # 5. 乘以 V
    # attn_weights 形状: (..., seq_len, seq_len)
    # V 形状: (..., seq_len, d_v)
    # 结果 out 形状: (..., seq_len, d_v)
    out = torch.einsum("...qk,...kd->...qd", attn_weight, V)

    return out

class multihead_self_attention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int=None,
                theta: float = 10000.0, device=None, dtype=None):
        super().__init__()
        """
        d_model: Transformer块输入维度
        num_heads: 注意力头数
        max_seq_len: RoPE最大序列长度
        theta: RoPE基数频率
        """
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads   # 计算每个头的向量维度

        self.W_qkv = Linear(d_model, 3 * d_model) # 所有头的qkv矩阵合并成一个大矩阵：输出维度out_dim = num_heads * d_head * 3
        # self.q_proj = Linear(d_model,d_model)
        # self.k_proj = Linear(d_model,d_model)
        # self.v_proj = Linear(d_model,d_model)

        # 根据max_seq_len判断是否启用RoPE
        if max_seq_len is not None:
            # theta>0 启用旋转位置编码；d_head 为每个头的维度
            self.rope = RotaryPositionalEmbedding(theta=theta, d_k=self.d_head, max_seq_len=max_seq_len) if theta > 0 else None
        else:
            self.rope = None

        self.w_out = Linear(d_model, d_model) # 输出投影矩阵

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor=None) -> torch.Tensor:
        '''
        x : 输入张量：(batch_size, seq_len, d_model)
        token_positions : 每个token的位置下标(batch_size, seq_len), 为None自动生成 0~seq_len-1
        return : (batch_size, seq_len, d_model)
        '''

        qkv = self.W_qkv(x) # (B, S, d_model) -> (B, S, 3*d_model)

        q,k,v = torch.split(qkv, self.d_model, dim=-1) # (B, S, 3*d_model) -> q/k/v: (B ,S, d_model)

        # # 独立计算
        # q = self.q_proj(x)
        # k = self.k_proj(x)
        # v = self.v_proj(x)

        # 拆分多头：把d_model 拆成 num_heads * d_head, num_heads放到seq前面，匹配RoPE代码
        # (B ,S ,num_heads * d_head) -> (B ,num_heads ,S ,d_head)
        q = rearrange(q, "... seq (num_heads d_head) -> ... num_heads seq d_head", num_heads=self.num_heads, d_head=self.d_head)
        k = rearrange(k, "... seq (num_heads d_head) -> ... num_heads seq d_head", num_heads=self.num_heads, d_head=self.d_head)
        v = rearrange(v, "... seq (num_heads d_head) -> ... num_heads seq d_head", num_heads=self.num_heads, d_head=self.d_head)

        seq_len = x.shape[-2]

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device) # 未传入位置时，默认连续位置0,1,2...len-1
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        # 使用tril(lower triangle) 构造下三角矩阵
        mask = torch.tril(torch.ones((seq_len, seq_len),device=q.device)).bool() # 掩码矩阵(seq_len seq_len)：只允许看当前以及历史token，不能看未来token

        output_head = scaled_dot_product_attention(q,k,v,mask=mask) # (B,n_head,S,d_head) -> (B,n_head,S,d_head),B和n均为批次维度，执行广播操作

        output_head = rearrange(output_head, "... num_heads seq d_head -> ... seq (num_heads d_head)") # 多头拼接：num_heads * d_head = d_model

        output = self.w_out(output_head) # 输出层投影

        return output

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, rope_theta: float) -> None:
        super().__init__()
        '''
        d_model: Transformer 块输入维度
        num_heads: 多头自注意力头数
        d_ff: 前馈网络中间层维度
        max_seq_len: RoPE 最大序列长度
        rope_theta: RoPE 基数频率
        '''
        # 子层1：因果多头自注意力 + 残差连接
        self.ln1 = RMSNorm(d_model) # 子层1的前置归一化(Pre-Norm)
        self.attn = multihead_self_attention(d_model, num_heads, max_seq_len, rope_theta)
        # 子层2：前馈网络 + 残差连接
        self.ln2 = RMSNorm(d_model) # 子层2的前置归一化(Pre-Norm)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        前置归一化(Pre-Norm)Transformer块:
        y = x + MHA(RMSNorm(x))
        z = y + FFN(RMSNorm(y))
        x: (batch_size, max_seq_len, d_model)
        return: (batch_size, max_seq_len, d_model)
        '''
        # 子层1 = 多头自注意力 + 残差连接
        y = x + self.attn(self.ln1(x)) # (B,S,d_model) -> (B,S,d_model)
        # 子层2 = 前馈网络 + 残差连接
        z = y + self.ffn(self.ln2(y)) # (B,S,d_model) -> (B,S,d_model)
        return z

class TransformerLM(nn.Module):
    def __init__(
            self, 
            d_model:int, 
            num_heads:int, 
            d_ff:int, 
            vocab_size:int, 
            context_length:int, 
            num_layers:int, 
            rope_theta:float
    ) -> None:
        super().__init__()
        '''
        d_model:int Transformer 块输入维度
        num_heads:int 多头自注意力头数
        d_ff:int 前馈网络中间层维度
        vocab_size:int 词表大小,决定词元嵌入矩阵维度
        context_length:int 最大上下文长度,决定RoPE的sin/cos缓存长度
        num_layers:int Transformer块堆叠层数
        rope_theta:float RoPE基数频率
        '''
        self.embed = Embedding(vocab_size, d_model)  # 词元嵌入
        self.transformerBlocks = nn.Sequential(
            *[TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta) for _ in range(num_layers)] # 列表推导式
        )    # 多层Transformer块堆叠
        '''
        等价写法
        self.TransformerBlocks = []
        for i in range(num_layers):
            trans_i = TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta)
            self.TransformerBlocks.append(trans_i)
        ===forward===
        # 输入 x 按顺序通过所有块的处理
        for block in self.TransformerBlocks:
            x = block(x)
        '''
        self.final_norm = RMSNorm(d_model)  # 最终层归一化
        self.llm_head = Linear(d_model, vocab_size) # 输出投影/预测头

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        '''
        输入: (batch_size, seq_len) 整数 token IDs
        输出: (batch_size, seq_len, vocab_size) 下一个 token 的logits
        '''
        x_embed = self.embed(tokens)                           # (B,S) -> (B,S,d_model)
        x_blocks = self.transformerBlocks(x_embed)             # (B,S,d_model) -> (B,S,d_model)
        llm_output = self.llm_head(self.final_norm(x_blocks))  # (B,S,d_model) -> (B,S,vocab_size)
        return llm_output

# 实现交叉熵损失
def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    '''
    logits: (batch_size, seq_len, vocab_size) 模型输出的未归一化分数
    targets: (batch_size, seq_len) 目标token在词表中的下标
    return: (,),所有位置的平均交叉熵损失
    '''
    # 交叉熵损失的计算: -log softmax(o)[target] = -(o[target] - max(o)) + log ∑ (o - max(o))
    # 先减最大值再取exp避免上溢, log与exp相互抵消
    
    # 1.默认不保留归约后的维度; 2.max返回的是元组(最大值, 最大值对应的下表)
    max_logits = logits.max(dim = -1)[0] # (B, S, V) -> (B, S)

    # max_logits.unsqueeze(-1) -> (B,S,1); 等价于max_logits[...,None]
    # max_logits.unsqueeze(-1).squeeze(-1) -> (B,S); squeeze(-1): 删除最后的维度，仅当该维度大小等于1

    # 在最后一维收集目标标签对应的logit值: logits[...,targets]; logits[targets]只能在第一维取元素, 与需求不符
    # 抽取出对应目标token的分值
    target_logit = torch.gather(logits, dim=-1, index = targets[..., None]).squeeze(-1) # (B,S,V),(B,S,1) -> (B,s)

    # 计算两项平移项(防上溢实现)
    term1 = -(target_logit - max_logits) # (B,S),(B,S) -> (B,S)

    # 广播减最大值并在词表维度上求和(B,S):
    exp_sum = torch.exp(logits - max_logits[...,None]).sum(dim=-1) #(B,S,V),(B,S,1) -> (B,S)

    # 逐token损失组合与均值输出

    # 逐位置损失计算(B, S)
    loss_per_token = term1 + torch.log(exp_sum)
    # 返回所有损失的均值
    return loss_per_token.mean()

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

                t = state.get("t",0.0) # 从状态字典中获取迭代步数，初值为0.0
                m = state.get("m",0.0) # 一阶矩向量 first moment vector
                v = state.get("v",0.0) # 二阶矩向量 second moment vector
                
                grad = p.grad.data # 获取损失关于参数p的梯度张量

                t += 1 # AdamW 里面t的取值范围为1~T, 代码中的初值为0，所以加一

                # 执行AdamW单步更新
                p.data -= lr * weight_decay * p.data # AdamW的权重衰减：单独对权重做衰减

                m_t = beta1 * m + (1 - beta1) * grad # 更新一阶矩估计
                v_t = beta2 * v + (1 - beta2) * (grad ** 2) # 更新二阶矩估计
                m_hat = m_t / (1 - beta1 ** t) # 用afa修正因子的分母调节一阶矩估计
                v_hat = v_t / (1 - beta2 ** t) # 用afa修正因子的分子调节二阶矩估计
                p.data -= lr * m_hat / (torch.sqrt(v_hat) + eps) # 执行梯度矩自适应更新(moment-adjusted)的权重更新

                state["t"] = t # 更新状态字典的迭代步数
                state["m"] = m_t # 保存一阶矩到最新状态
                state["v"] = v_t # 保存二阶矩到最新状态

        return loss

def learning_rate_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    '''
    it: int  当前迭代步数 t(t 从0开始);实际训练t应该从1开始
    max_learning_rate: float  α_max，最大学习率
    min_learning_rate: float  α_min，最小（最终）学习率
    warmup_iters: int  T_w，预热迭代数
    cosine_cycle_iters: int  T_c，余弦退火的结束迭代
    return: float，第 it 步使用的学习率 α_t
    '''
    # 预热阶段: 学习率从0线性升到max_learning_rate
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    # 余弦退火阶段: 按余弦曲线从max_learning_rate衰减到min_learning_rate
    elif warmup_iters <= it and it <= cosine_cycle_iters:
        return min_learning_rate + 1/2 * (1 + math.cos((it - warmup_iters)/(cosine_cycle_iters - warmup_iters) * math.pi)) * (max_learning_rate - min_learning_rate)
    # 退火结束保持min_learning_rate
    else:
        return min_learning_rate

# 实现梯度裁剪
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:
    '''
    把所有参数的梯度当成一个大向量, 计算整体的ℓ2 范数
    parameters: 待裁剪梯度的参数集合（或参数组）
    max_l2_norm: float  M，允许的梯度最大 ℓ2 范数
    1. p.grad.pow(2).sum().item(): 对单个参数 梯度张量内的所有元素求平方和，得到该参数张量 梯度的平方和
    2. sum(... for p in parameters): 对所有参数张量的梯度平方和求和，得到所有参数的梯度的平方和
    '''
    # 💡 核心修复：转成 list，防止生成器被第一次遍历耗尽
    parameters = list(parameters) 
    l2_norm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in parameters if p.grad is not None))

    # 只在范数超过阈值时整体按比例缩放，方向不变(原地修改)
    if l2_norm > max_l2_norm:
        for p in parameters:
            with torch.no_grad():
                if p.grad is not None:
                    p.grad *= max_l2_norm / (l2_norm + eps)

# 实现数据加载
def get_batch(x: np.ndarray, batch_size: int, context_length: int, device: str) -> tuple[torch.Tensor,torch.Tensor]:
    '''
    x: np.ndarray  一维整数数组，元素为 token ID
    batch_size: int  B，批大小
    context_length: int  L，每条样本的上下文长度
    device: str  设备字符串，如 'cpu' 或 'cuda:0'
    return: (input_seq, target_seq)，形状均为 (batch_size, context_length)
    '''
    # 随机采样B个起始下标: 取值范围[0, len(x) - L + 1), 保证下标从起始下标出发, 连续取L个token不会越界
    indices = np.random.randint(0, len(x) - context_length , size = batch_size) # 最大起始下标为len(x) - L, 句子里最后一个元素的下标为len(x) - L + L -1 < len(x)

    # indices[:,None] 将indices的形状从(B,)变成(B,1), 与(B,L)进行广播相加后形状变为(B,L)
    # 1 -> 1 2 3 L, 2 -> 2 3 4 L+1, m -> m m+1 m+2 m+L-1
    # m m m ...m + 0 1 2 ...L-1 = m m+1 m+2 m+L-1
    input_seq = x[indices[:,None] + np.arange(0, context_length)]  # (len(x),), (B, L) -> (B, L): 以扩展后的下标数组为索引, 在x的第一个维度上取元素

    indices += 1 # target的起始下标全部加1
    target_seq = x[indices[:,None] + np.arange(0, context_length)] # (B, L)

    # 转为torch张量，存到指定设备上
    input_seq_torch = torch.tensor(input_seq, device=device)
    target_seq_torch = torch.tensor(target_seq, device=device)

    return (input_seq_torch, target_seq_torch)

# 实现模型检查点保存与加载
def save_checkpoint(model: nn.Module,
                    optimizer: Optimizer,
                    iteration: int,
                    out) -> None:
    '''
    model: torch.nn.Module  模型
    optimizer: torch.optim.Optimizer  优化器
    iteration: int  当前的迭代步数
    out: 保存路径或文件对象
    '''
    # state_dict() 返回保存全部可学习权重的字典; 优化器同理(AdamW的m/v等状态也在里面)
    torch.save(
        {
            "model": model.state_dict(),       # 模型权重
            "optim": optimizer.state_dict(),   # 优化器状态
            "iter_num": iteration # 迭代步数：恢复学习率调度要用
        },
        out
    )


def load_checkpoint(src, model: nn.Module, optimizer: Optimizer = None) -> int:
    '''
    src: 检查点路径或文件对象
    return: int，检查点中保存的迭代步数
    '''
    device = next(model.parameters()).device # 加载到模型当前所在的设备上
    state_dic = torch.load(src, map_location=device, weights_only=False)
    model.load_state_dict(state_dic["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state_dic["optim"])

    return state_dic["iter_num"]