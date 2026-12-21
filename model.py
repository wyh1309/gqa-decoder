"""Minimal decoder exercise scaffold.

Only interfaces are provided here. Implement the model as an exercise.
"""
import math
import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """单层 causal self-attention 的接口。

    这是“单层组件”，所以这里只接收这一层需要的参数：
    self.d_model、n_head。vocab_size、n_layer、max_len 属于 TinyDecoder，
    不应该传给这个类。

    head_dim 不作为参数传入，而是由实现者计算：
    head_dim = self.d_model // n_head = self.d_model // self.n_head = 16。
    """

    # self.d_model: int，输入和输出向量的宽度，例如 self.d_model。
    # n_head: int，并行 attention head 的数量，例如 self.n_head。
    # 自动推导：head_dim = d_model // n_head，例如 self.d_model // self.n_head = 16。
    # 这个类不负责 vocab_size、n_layer、max_len。
    # 返回：初始化后的 attention 模块；当前练习只保留接口。
    def __init__(self, d_model, n_head):
        """保存单层 attention 所需的维度配置。"""
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.W_Q = nn.Linear(self.d_model,self.d_model)
        self.W_K = nn.Linear(self.d_model,self.d_model)
        self.W_V = nn.Linear(self.d_model,self.d_model)
        self.W_O = nn.Linear(self.d_model,self.d_model)

    # x: [T, self.d_model]，一段长度为 T 的 hidden states。
    # 返回 output: [T, self.d_model]，每个位置经过 causal attention 后的向量。
    # 第 t 个位置只能看见位置 0 到 t，不能看见未来位置。
    def forward(self, x:torch.tensor):
        """计算整段序列的 causal attention。"""
        #calculate Q K V
        T = x.shape[0]
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)  
        Q = Q.reshape(T, self.n_head, self.head_dim).transpose(0,1) #[4,T,16]
        K = K.reshape(T, self.n_head, self.head_dim).transpose(0,1)
        V = V.reshape(T, self.n_head, self.head_dim).transpose(0,1)
        #output
        tensor_list = []
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        for i in range(self.n_head):
            scores_i = Q[i] @ K[i].T / math.sqrt(self.head_dim)       
            scores_i = scores_i.masked_fill(causal_mask, float('-inf'))
            A_i = torch.softmax(scores_i, dim=-1)
            Z_i = A_i @ V[i]
            tensor_list.append(Z_i)
        Z_concat = torch.cat(tensor_list, dim=-1)
        output = self.W_O(Z_concat)
        return output
    
    # x_t: [self.d_model]，当前时间步的 hidden state。
    # pos: int，当前 token 在序列中的绝对位置，范围通常是 [0, max_len)。
    # cache: (K, V)，当前 attention 层过去已经缓存的 key/value。
    #   K: [n_head, T_cached, head_dim]
    #   V: [n_head, T_cached, head_dim]
    # 返回：
    #   output: [self.d_model]，当前 token 的 attention 输出。
    #   updated_cache: (K, V)，把当前 token 追加后得到的新 cache；
    #   新 K/V 的形状都是 [n_head, T_cached + 1, head_dim]。
    def decode_step(self, x_t, pos, cache):
        """计算一个 token 的增量 attention，并返回更新后的 KV cache。"""
        Q = self.W_Q(x_t)
        K = self.W_K(x_t)
        V = self.W_V(x_t)
        Q = Q.reshape(1, self.n_head, self.head_dim).transpose(0,1) #[4,1,16]
        K = K.reshape(1, self.n_head, self.head_dim).transpose(0,1)
        V = V.reshape(1, self.n_head, self.head_dim).transpose(0,1)
        K_cache = torch.cat([cache[0],K],dim=1)
        V_cache = torch.cat([cache[1],V],dim=1)
          #output
        tensor_list = []
        for i in range(self.n_head):
            scores_i = Q[i] @ K_cache[i].T / math.sqrt(self.head_dim)       
            A_i = torch.softmax(scores_i, dim=-1)
            Z_i = A_i @ V_cache[i]
            tensor_list.append(Z_i)
        Z_concat = torch.cat(tensor_list, dim=-1)
        output = self.W_O(Z_concat).squeeze(0)
        updated_cache = [K_cache,V_cache]
        return output,updated_cache        


class Block(nn.Module):
    """单个 decoder block 的接口。

    一个 Block 通常包含 attention、MLP、残差连接和 normalization。
    这些结构由你实现；这里仅约定输入输出形状。
    """

    # self.d_model: int，hidden state 宽度，例如 self.d_model。
    # n_head: int，attention head 数量，例如 self.n_head。
    # head_dim 仍然由 d_model // n_head 自动得到 16。
    # 返回：初始化后的单层 Block；当前练习只保留接口。
    def __init__(self, d_model, n_head):
        """初始化一个 decoder block。"""
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.mlp = self.mlp = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.ReLU(),                
            nn.Linear(4*d_model, d_model),
            )
        self.attention = CausalSelfAttention(self.d_model,self.n_head)


    # x: [T, self.d_model]，整段序列的 hidden states。
    # 返回 output: [T, self.d_model]，形状保持不变。
    def forward(self, x):
        """计算整段序列经过本 Block 后的结果。"""
        a = x + self.attention.forward(self.ln1(x))
        output = a + self.mlp(self.ln2(a))
        return output


    # x_t: [self.d_model]，当前 token 的 hidden state。
    # pos: int，当前 token 的绝对位置。
    # cache: 当前 Block 内 attention 层的 cache，即 (K, V)：
    #   K/V: [n_head, T_cached, head_dim]。
    # 返回 output: [self.d_model]。
    # 返回 updated_cache: (K, V)，其中 K/V 为
    #   [n_head, T_cached + 1, head_dim]。
    def decode_step(self, x_t, pos, cache):
        """计算当前 token 的增量 Block 路径。"""
        a,updated_cache = self.attention.decode_step(self.ln1(x_t),pos,cache)
        a = a + x_t
        output = a + self.mlp(self.ln2(a))
        return output,updated_cache


class TinyDecoder(nn.Module):
    """完整 Tiny Decoder 的接口。

    默认规格是：
    vocab_size=128、self.d_model=self.d_model、n_layer=2、n_head=self.n_head、max_len=128。
    head_dim 不需要用户传入，由 self.d_model // n_head 自动计算为 16。

    这个类负责组合 token embedding、position embedding、多个 Block，
    以及把最后的 hidden state 映射回 vocab_size 维 logits。
    """

    # vocab_size: int，词表大小，例如 128；决定 token id 的合法范围 [0, 128)。
    # self.d_model: int，hidden state 宽度，例如 self.d_model。
    # n_layer: int，Block 层数，例如 2；决定 cache 中有几份 (K, V)。
    # n_head: int，每个 Block 中 attention head 数，例如 self.n_head。
    # max_len: int，支持的最大序列长度，例如 128。
    # 自动推导：head_dim = d_model // n_head = 16。
    # 返回：初始化后的完整 decoder；当前练习只保留接口。
    def __init__(self, vocab_size=128, d_model=64, n_layer=2, n_head=4, max_len=128):
        """初始化完整 decoder 的规格和各层组件。"""
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layer = n_layer
        self.n_head = n_head
        self.max_len = max_len
        self.head_dim = d_model // n_head
        self.token_embedding = nn.Embedding(vocab_size, d_model)  
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.ln = nn.LayerNorm(d_model)  
        self.transform = nn.Linear(d_model,vocab_size)
        self.Block0 = Block(self.d_model,self.n_head)
        self.Block1 = Block(self.d_model,self.n_head)
        


    # ids: [T]，一维 LongTensor；每个元素是一个 token id，范围为 [0, vocab_size)。
    # 返回 logits: [T, vocab_size]；第 t 行是位置 t 对下一个 token 的预测分数。
    # 这是全量路径，会一次性计算长度为 T 的完整序列。
    def forward_full(self, ids):
        """计算整段 token 序列每个位置的 logits。"""
        positions = torch.arange(ids.size(0), device=ids.device)
        token_vectors = self.token_embedding(ids)
        position_vectors = self.position_embedding(positions)
        full_vectors = token_vectors + position_vectors
        output = self.ln(self.Block1.forward((self.Block0.forward(full_vectors))))
        output = self.transform(output)
        return output
                                             


    # token_id: int 或 0 维 LongTensor，当前输入 token，范围 [0, vocab_size)。
    # pos: int，当前 token 的绝对位置，范围通常为 [0, max_len)。
    # cache: 长度为 n_layer 的 list，每一层对应一个 (K, V)：
    #   cache[layer][0] / K: [n_head, T_cached, head_dim]
    #   cache[layer][1] / V: [n_head, T_cached, head_dim]
    # 返回 logits: [vocab_size]，当前 token 位置的输出分数。
    # 返回 updated_cache: 长度仍为 n_layer 的 list；每层 K/V 变为
    #   [n_head, T_cached + 1, head_dim]。
    # 第一次调用时通常传入 init_cache() 的结果。
    def decode_step(self, token_id, pos, cache):
        """计算一个 token 的增量路径，并更新所有层的 KV cache。"""
        device = self.token_embedding.weight.device
        token_id = torch.as_tensor(token_id, dtype=torch.long, device=device)
        pos = torch.as_tensor(pos, dtype=torch.long, device=device)
        token_vector = self.token_embedding(token_id)
        position_vector = self.position_embedding(pos)
        full_vector = token_vector + position_vector
        a1, cache1 = self.Block0.decode_step(full_vector, pos, cache[0])
        a2, cache2 = self.Block1.decode_step(a1, pos, cache[1])
        output = self.ln(a2)
        output = self.transform(output)
        updated_cache = [cache1, cache2]
        return output,updated_cache
        

    # 无 tensor 输入。
    # 返回 cache: 长度为 n_layer 的 list。
    # 每一层都是 (K, V)，初始时：
    #   K: [n_head, 0, head_dim]
    #   V: [n_head, 0, head_dim]
    # 对默认规格来说，每层初始 cache 是 [self.n_head, 0, 16]，一共有 2 层。
    def init_cache(self):
        """创建所有 decoder layer 的空 KV cache。"""
        cache = []
        for _ in range(self.n_layer):
            K = torch.empty(self.n_head, 0, self.head_dim)
            V = torch.empty(self.n_head, 0, self.head_dim)
            cache.append([K,V])
        return cache
