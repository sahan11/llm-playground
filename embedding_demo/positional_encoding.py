import torch
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from input_target_pair.input_target_pair import create_dataloader_v1, raw_text


if __name__ == "__main__":
    vocab_size  = 50257
    output_dim  = 256
    max_length  = 4

    token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

    dataloader = create_dataloader_v1(
        raw_text, batch_size=8, max_length=max_length,
        stride=max_length, shuffle=False, drop_last=True, num_workers=0
    )
    inputs, targets = next(iter(dataloader))

    print("=" * 50)
    print("  Positional Encoding Demo")
    print("=" * 50)
    print(f"  vocab_size  : {vocab_size}")
    print(f"  output_dim  : {output_dim}")
    print(f"  max_length  : {max_length}")
    print(f"\n  Token IDs (inputs):")
    print(f"  {inputs}")
    print(f"\n  Inputs shape : {inputs.shape}")

    token_embeddings = token_embedding_layer(inputs)
    print(f"\n  Token embeddings shape : {token_embeddings.shape}")

    pos_embedding_layer = torch.nn.Embedding(max_length, output_dim)
    pos_embeddings      = pos_embedding_layer(torch.arange(max_length))
    print(f"  Pos   embeddings shape : {pos_embeddings.shape}")


    #Same positional embeddings are applied across the batches of data
    #broadcasting rules 

    input_embeddings = token_embeddings + pos_embeddings
    print(f"  Final input  emb shape : {input_embeddings.shape}")
