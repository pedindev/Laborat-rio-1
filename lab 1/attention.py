import torch
import torch.nn as nn
import math

class SelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        self.d_k = d_k
        
        #Cria as camadas que projetam a entrada em Q, K e V
        self.W_q = nn.Linear(d_model, d_k)
        self.W_k = nn.Linear(d_model, d_k)
        self.W_v = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: input (batch_size, seq_len, d_model)
        
        # 2. Gera as matrizes Query, Key e Value
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 3. Calcula o Score:
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 4. Aplica Softmax para obter probabilidades 
        attn_weights = torch.softmax(scores, dim=-1)

        # 5. Multiplica os pesos pelos Valores (V)
        output = torch.matmul(attn_weights, V)
        
        return output, attn_weights