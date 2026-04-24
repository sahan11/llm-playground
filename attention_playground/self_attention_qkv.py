


import torch.nn as nn
import torch

class SelfAttention_V1(nn.Module):

    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out)
        self.W_key = nn.Linear(d_in, d_out)
        self.W_value = nn.Linear(d_in, d_out)

    def forward(self, x):
        query = x @ self.W_query
        key = x @ self.W_key
        value = x @ self.W_value

        attention_scores = query @ key
        attention_weights = torch.softmax(attention_scores / query.shape[-1] ** 0.5, dim=-1)
        context_vector = attention_weights @ value
        return context_vector
    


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
    W_query = torch.nn.Linear(torch.rand(d_in, d_out), requires_grad=False)
    W_key = torch.nn.Linear(torch.rand(d_in, d_out), requires_grad=False)
    W_value = torch.nn.Linear(torch.rand(d_in, d_out), requires_grad=False)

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
    attn_scores_2 = query_2 @ key.T
    print(f"attention_scores2: {attn_scores_2}")

    attn_scores = query @ key.T
    print(attn_scores)

    d_k = key.shape[-1]
    attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim = -1)
    print(attn_weights_2)
    print(d_k)

    attn_weights = torch.softmax(attn_scores / d_k**0.5, dim=-1)
    print(attn_weights)
    print(d_k) 

    context_vector_2 = attn_weights_2 @ value
    print(f"Context vector for 2: {context_vector_2}")

    print("==================RUNNING ATTENTION MECHANISM===================")
    torch.manual_seed(123)
    sa_v1 = SelfAttention_V1(d_in=d_in, d_out=d_out)
    print(sa_v1(inputs))



def demo_why_scale_by_sqrtd_k():
    import torch
    tensor = torch.tensor([0.1, -0.2, 0.3, -0.2, 0.5])

    softmax_result = torch.softmax(tensor, dim=-1)
    print(f"Softmax without scaling: {softmax_result}")

    scaled_softmax_result = torch.softmax(tensor * 8, dim=-1)
    print(f"Softmax with scaling(tensor * 8): {scaled_softmax_result}")

def compute_variance_randomexpr(dim, num_trials=1000):
    import numpy as np
    dot_products = []
    scaled_dot_products = []

    #Generate multiple random vectors and compute dot products
    for _ in range(num_trials):
        q = np.random.randn(dim)
        k = np.random.randn(dim)

        #Compute dot product
        dot_product = np.dot(q, k)
        dot_products.append(dot_product)

        #Scale the product by sqrt(dim)
        scaled_dot_product = dot_product / np.sqrt(dim)
        scaled_dot_products.append(scaled_dot_product)

    #Calculate the variance 
    variance_before_scaling = np.var(dot_products)
    variance_after_scaling = np.var(scaled_dot_products)

    return variance_before_scaling, variance_after_scaling


def test_variance():

    #Test for dim = 5
    variance_before_5, variance_after_5 = compute_variance_randomexpr(5)
    print(f"Variance before scaling(dim = 5): {variance_before_5}")
    print(f"Variance after scaling(dim = 5): {variance_after_5}")
    variance_before_20, variance_after_20 = compute_variance_randomexpr(20)
    print(f"Variance before scaling(dim = 20): {variance_before_20}")
    print(f"Variance after scaling(dim = 20): {variance_after_20}")

if __name__ == "__main__":
    main()
    demo_why_scale_by_sqrtd_k()
    test_variance()




    
