import torch
from self_attention_qkv import SelfAttention_V1



class CausalAttention(torch.nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias = False):
        super().__init__()
        self.d_out = d_out
        self.W_query = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = torch.nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim = -1)

        attn_weights = self.dropout(attn_weights)
        context_vec = attn_weights @ values
        return context_vec

def main():
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89], # Your     (x^1)
        [0.55, 0.87, 0.66], # journey  (x^2)
        [0.57, 0.85, 0.64], # starts   (x^3)
        [0.22, 0.58, 0.33], # with     (x^4)
        [0.77, 0.25, 0.10], # one      (x^5)
        [0.05, 0.80, 0.55]] # step     (x^6)
    )

    d_in = 3
    d_out = 2

    sa_v1 = SelfAttention_V1(d_in, d_out)
    queries  = sa_v1.W_query(inputs)
    keys = sa_v1.W_key(inputs)
    attention_scores = queries @ keys.T
    attn_weights = torch.softmax(attention_scores / keys.shape[-1] ** 0.5, dim = -1)
    print(f"Attention Weights:\n{attn_weights}\n")

    context_length = attention_scores.shape[0]
    mask_simple = torch.tril(torch.ones(context_length, context_length))
    print(f"Lower Triangular Mask (mask_simple):\n{mask_simple}\n")

    masked_simple = mask_simple * attn_weights
    print(f"Masked Attention Weights (mask_simple * attn_weights):\n{masked_simple}\n")

    row_sums = masked_simple.sum(dim=1, keepdim=True)
    masked_simple_norm = masked_simple / row_sums
    print(f"Row-normalized Masked Attention Weights:\n{masked_simple_norm}\n")

    #It is obvious taht this will lead to a data leakage problem, because the wirhgts are calculated on the basis of the future tokens 
    #Therefore while computing attention scores initialize them to negative infinity
    mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
    masked = attention_scores.masked_fill(mask.bool(), -torch.inf)
    print(masked)

    attn_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, dim=-1)
    print(attn_weights)

    #Applying the dropout on this 
    torch.manual_seed(123)
    dropout = torch.nn.Dropout(0.5)
    example = torch.ones(6, 6)
    print(dropout(example))


    #Applying the Causal attention with batch 
    batch = torch.stack((inputs, inputs), dim = 0)
    print(batch.shape)

    torch.manual_seed(123)
    context_length = batch.shape[1]
    ca = CausalAttention(d_in, d_out, context_length, 0.0)
    context_vecs = ca(batch)
    print("context_vecs.shape:", context_vecs.shape)
    print(context_vecs)

if __name__ == "__main__":
    main()



