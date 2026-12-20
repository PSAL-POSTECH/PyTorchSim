import os
import sys
import math
import copy
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result, f32, f32_reference

def clones(module, N):
    "Produce N identical layers."
    return torch.nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class my_MultiheadAttention(torch.nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(my_MultiheadAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(torch.nn.Linear(d_model, d_model, dtype=torch.bfloat16), 4)
        self.attn = None

    def forward(self, query, key, value):
        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [
            lin(x).view(-1, self.h, self.d_k).transpose(0, 1)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) Apply attention on all the projected vectors in batch.
        scores = torch.matmul(key, query.transpose(-2, -1)) / math.sqrt(self.d_k)
        p_attn = scores.softmax(dim=-2)
        x = torch.matmul(value.transpose(-1, -2), p_attn)
        # 3) "Concat" using a view and apply a final linear.
        x = (
            x.view(-1, self.h * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)

class EncoderBlock(torch.nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(EncoderBlock, self).__init__()
        self.multihead_attn = my_MultiheadAttention(num_heads, embed_dim)
        self.layer_norm = torch.nn.LayerNorm(embed_dim, dtype=torch.bfloat16)
        self.ffn1 = torch.nn.Linear(embed_dim, embed_dim*4, dtype=torch.bfloat16)
        self.act = torch.nn.ReLU()
        self.ffn2 = torch.nn.Linear(embed_dim*4, embed_dim, dtype=torch.bfloat16)

    def forward(self, x):
        result = self.multihead_attn(x, x, x).reshape(x.shape)
        result = self.layer_norm(result+x)

        ffn1_result = self.ffn1(result)
        act_result = self.act(ffn1_result)
        ffn2_result = self.ffn2(act_result)
        return self.layer_norm(ffn2_result + result)

def test_EncoderBlock(device, head=12, embed_dim=768, input_seq=512):
    cpu_query = torch.randn(1, input_seq, embed_dim, dtype=torch.bfloat16)
    encoder_block = EncoderBlock(embed_dim, head)
    cpu_res = f32_reference(encoder_block)(cpu_query.float())

    query = cpu_query.clone().to(device=device)
    encoder_block.to(device=device)
    opt_fn = torch.compile(dynamic=False)(encoder_block)
    res = opt_fn(query)

    check_result("Encoder Block Forwrad", res, cpu_res, rtol=5e-2, atol=5e-2)

def test_Attention(device, head=16, seq=512, d_k=64):
    def attention(query, key, value):
        import math
        d_k = query.size(-1)
        scores = torch.matmul(key, query.transpose(-2, -1)) / math.sqrt(d_k)
        p_attn = scores.softmax(dim=-2)
        return torch.matmul(value.transpose(-1, -2), p_attn)

    torch.manual_seed(0)
    query = torch.randn(head, seq, d_k, dtype=torch.bfloat16).to(device=device)
    key = torch.randn(head, seq, d_k, dtype=torch.bfloat16).to(device=device)
    value = torch.randn(head, seq, d_k, dtype=torch.bfloat16).to(device=device)

    opt_fn = torch.compile(dynamic=False)(attention)
    res = opt_fn(query, key, value)

    cpu_res = attention(*f32((query.cpu(), key.cpu(), value.cpu())))
    check_result("Attention Forward", res, cpu_res, rtol=5e-2, atol=5e-2)

def test_MHA(device, num_heads=12, embed_dim=768, input_seq=512):
    MHA = my_MultiheadAttention(num_heads, embed_dim)
    cpu_query = torch.randn(input_seq, embed_dim, dtype=torch.bfloat16)
    cpu_res = f32_reference(MHA)(*f32((cpu_query, cpu_query, cpu_query)))

    query = cpu_query.clone().to(device=device)
    MHA.to(device=device)
    opt_fn = torch.compile(dynamic=False)(MHA)
    res = opt_fn(query, query, query)

    check_result("MHA Forward", res, cpu_res, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_EncoderBlock(device)
    # test_Attention(device, head=16, seq=512, d_k=64)
    # test_MHA(device, num_heads=12, embed_dim=768)
