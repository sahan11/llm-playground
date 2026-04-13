import os
import re
import pypdf


CACHE_FILE = "harrypotter.txt"


# ── Helper ──────────────────────────────────────────────────────────────────
def load_raw_text(cache_file: str = CACHE_FILE) -> str:
    if os.path.exists(cache_file):
        print(f"[cache] Loading text from '{cache_file}'...")
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()
    print("[cache] Parsing PDF (this may take a moment)...")
    reader   = pypdf.PdfReader("harrypotter.pdf")
    raw_text = "".join(page.extract_text() for page in reader.pages)
    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(raw_text)
    print(f"[cache] Saved to '{cache_file}'.")
    return raw_text


def preprocess(text: str) -> list[str]:
    tokens = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    return [t.strip() for t in tokens if t.strip()]


# ── Tokenizer V1 (no unknown-token handling) ────────────────────────────────
class SimpleTokenizerV1:
    def __init__(self, vocab: dict):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text: str) -> list[int]:
        tokens = preprocess(text)
        return [self.str_to_int[t] for t in tokens]

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(r"\s+([,.?!'\"()])", r'\1', text)


# ── Tokenizer V2 (handles unknown tokens) ───────────────────────────────────
class SimpleTokenizerV2:
    def __init__(self, vocab: dict):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text: str, **kwargs) -> list[int]:
        tokens = preprocess(text)
        tokens = [t if t in self.str_to_int else "<|unk|>" for t in tokens]
        return [self.str_to_int[t] for t in tokens]

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(r"\s+([,.?!'\"()])", r'\1', text)


if __name__ == "__main__":
    raw_text     = load_raw_text()
    preprocessed = preprocess(raw_text)

    print("=" * 55)
    print("  Simple Tokenizer Demo")
    print("=" * 55)
    print(f"  Total characters : {len(raw_text)}")
    print(f"  Total tokens     : {len(preprocessed)}")

    # Build vocab V1
    all_words  = sorted(set(preprocessed))
    vocab_v1   = {token: i for i, token in enumerate(all_words)}
    print(f"  Vocab size (V1)  : {len(vocab_v1)}")

    # Build vocab V2 (with special tokens)
    all_tokens_v2 = sorted(set(preprocessed)) + ["<|endoftext|>", "<|unk|>"]
    vocab_v2      = {token: i for i, token in enumerate(all_tokens_v2)}
    print(f"  Vocab size (V2)  : {len(vocab_v2)}")

    # Demo V2
    tokenizer = SimpleTokenizerV2(vocab=vocab_v2)
    text1 = "Do you have blueberries?"
    text2 = "Avada Kedavra, to Peter Mckinnon"
    text  = " <|endoftext|> ".join((text1, text2))

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print("\n--- SimpleTokenizerV2 Demo ---")
    print(f"  Original : {text}")
    print(f"  Encoded  : {encoded}")
    print(f"  Decoded  : {decoded}")
