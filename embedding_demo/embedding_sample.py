import torch


if __name__ == "__main__":
    input_ids = torch.tensor([2, 3, 5, 1])
    vocab_size = 6
    output_dim = 3

    torch.manual_seed(123)
    embedding_layer = torch.nn.Embedding(vocab_size, output_dim)  # simple lookup table

    print("=" * 50)
    print("  Embedding Layer Demo")
    print("=" * 50)
    print(f"  vocab_size : {vocab_size}")
    print(f"  output_dim : {output_dim}")
    print("\n  Full embedding weight matrix:")
    print(embedding_layer.weight)
    print("\n  Embedding for token id=3:")
    print(embedding_layer(torch.tensor([3])))
    print("\n  Embeddings for input_ids:", input_ids.tolist())
    print(embedding_layer(input_ids))
