import tiktoken


if __name__ == "__main__":
    print("=" * 50)
    print("  BPE Tokenizer Demo (tiktoken / GPT-2)")
    print("=" * 50)
    print(f"  tiktoken version : {tiktoken.__version__}")

    tokenizer = tiktoken.get_encoding("gpt2")

    text = ("Hello, do you like tea? <|endoftext|> In the sunlit terraces"
            "of someunknownPlace.")

    integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    decoded  = tokenizer.decode(integers)

    print(f"\n  Input text   : {text}")
    print(f"\n  Token IDs    : {integers}")
    print(f"\n  Decoded back : {decoded}")
