





def main():
    import torch
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89], # Your     (x^1)
        [0.55, 0.87, 0.66], # journey  (x^2)
        [0.57, 0.85, 0.64], # starts   (x^3)
        [0.22, 0.58, 0.33], # with     (x^4)
        [0.77, 0.25, 0.10], # one      (x^5)
        [0.05, 0.80, 0.55]] # step     (x^6)
    )

    x_2 = inputs[1]
    d_in = inputs.shape[1]
    d_out = 2

    torch.manual_seed(123)
    W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
    W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
    W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

    print(W_query)
    print(W_key)
    print(W_value)

    query = inputs @ W_query
    key = inputs @ W_key
    value = inputs @ W_value

    print(query.shape)
    print(key.shape)
    print(value.shape)

    query_2 = query[1]
    attn_scores_2 = query_2 @ key
    print(attn_scores_2)

    attn_scores = query @ key.T
    print(attn_scores)

    d_k = key.shape[-1]
    # attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim = -1)
    # print(attn_weights_2)
    # print(d_k)

    attn_weights = torch.softmax(attn_scores / d_k**0.5, dim=-1)
    print(attn_weights)
    print(d_k) 


if __name__ == "__main__":
    main()
