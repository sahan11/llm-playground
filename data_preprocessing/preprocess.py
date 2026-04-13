import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from tokenization.simple_tokenizer import SimpleTokenizerV2, load_raw_text
from input_target_pair.input_target_pair import  create_dataloader_v1
import torch

def preprocess(txt=""):
    import re
    result = re.split(r'([,.:;?_!"()\']|--|\s)', txt)
    result = [item.strip() for item in result if item.strip()]
    return result



def main():
    txt_path = os.path.join(os.path.dirname(__file__), '..', 'tokenization', 'harrypotter.txt')
    raw_text = load_raw_text(cache_file=txt_path)

    result = preprocess(raw_text)

    #Prepare the vocabulary
    all_words_set = sorted(set(result)) + ["<|endoftext|>", "<|unk|>"]
    vocab = {s:i for i, s in enumerate(all_words_set)}
    tokenizer = SimpleTokenizerV2(vocab=vocab)
    encoded_text = tokenizer.encode(raw_text)
    # decoded_text = tokenizer.decode(encoded_text)

    # print("Some random tokens in between are: \n", result[200:250])
    # print("Encoded text: \n", encoded_text[200:250])
    # print("Check to see if after decoding the position remains same\n", preprocess(decoded_text)[200:250])


    # Creates a Dataloader which returns an iterator
    # which gives input/output pairs in batches.
    # NOTE: create_dataloader_v1 uses tiktoken (GPT-2 BPE) internally,
    #       so token IDs can be 0–50256. The token embedding layer must
    #       be sized to 50257, NOT to SimpleTokenizerV2's vocab size.
    max_length    = 256
    embedding_dim = 256
    bpe_vocab_size = 50257  # tiktoken GPT-2 vocab size
    my_vocab_size = len(vocab)

    dataloader = create_dataloader_v1(
        raw_text, batch_size=8, max_length=max_length,
        stride=128, shuffle=True, drop_last=True, num_workers=0, tokenizer=tokenizer
    )

    token_embedding_layer = torch.nn.Embedding(my_vocab_size, embedding_dim)
    pos_embedding_layer   = torch.nn.Embedding(max_length, embedding_dim)

    inputs, targets      = next(iter(dataloader))
    token_embeddings     = token_embedding_layer(inputs)
    pos_embeddings       = pos_embedding_layer(torch.arange(max_length))
    input_embeddings     = token_embeddings + pos_embeddings

    print("=" * 55)
    print("  Preprocessing Pipeline — One Batch Forward Pass")
    print("=" * 55)
    print(f"  Raw text length      : {len(raw_text)} chars")
    print()
    print("  --- Tokenizer ---")
    print(f"  Tokenizer            : SimpleTokenizerV2 (word-level)")
    print(f"  Vocab size           : {my_vocab_size}  ← embedding table sized to this")
    print(f"  (BPE/tiktoken would  : {bpe_vocab_size})")
    print(f"  Embedding dim        : {embedding_dim}")
    print(f"  Max sequence length  : {max_length}")
    print()
    print("  --- Batch shapes ---")
    print(f"  inputs shape         : {inputs.shape}   (batch, seq_len)")
    print(f"  targets shape        : {targets.shape}   (batch, seq_len)")
    print()
    print("  --- Embedding shapes ---")
    print(f"  token_embeddings     : {token_embeddings.shape}  (batch, seq_len, emb_dim)")
    print(f"  pos_embeddings       : {pos_embeddings.shape}          (seq_len, emb_dim)")
    print(f"  input_embeddings     : {input_embeddings.shape}  (batch, seq_len, emb_dim)  ← ready for transformer")


    








if __name__ == "__main__":
    main()