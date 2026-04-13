import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader

with open("../tokenization/harrypotter.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride): #stride gives us how much to slide for the next context window
        self.input_ids = []
        self.target_ids = []

        #Tokenize the entire text
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        #Use a sliding window to chunk the text
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:max_length + i]
            output_chunk = token_ids[i + 1: max_length + i + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(output_chunk))

    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]
    
def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0, tokenizer=None):
    #Initialize the tokenizer

    if(tokenizer == None):
        tokenizer = tiktoken.get_encoding("gpt2")

    #Create dataset
    dataset = GPTDatasetV1(txt=txt, tokenizer=tokenizer, max_length=max_length, stride=stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader


if __name__ == "__main__":
    tokenizer = tiktoken.get_encoding("gpt2")
    enc_text = tokenizer.encode(raw_text)
    enc_sample = enc_text[100:]
    context_size = 4

    x = enc_sample[:context_size]
    y = enc_sample[1:context_size + 1]

    print("=" * 50)
    print("Input / Target Pairs Demo")
    print("=" * 50)
    print(f"\nTotal tokens in text : {len(enc_text)}")
    print(f"\nInput  (x) : {x}")
    print(f"Target (y) : {y}")

    print("\n--- Token ID pairs ---")
    for i in range(1, context_size + 1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        print(f"  {list(context)} -----> {desired}")

    print("\n--- Word pairs ---")
    for i in range(1, context_size + 1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        print(f"  {tokenizer.decode(context)!r} -----> {tokenizer.decode([desired])!r}")

    print("\n--- DataLoader Demo ---")
    print(f"PyTorch version : {torch.__version__}")
    dataloader = create_dataloader_v1(raw_text, batch_size=1, max_length=4, stride=1, shuffle=False, tokenizer=tokenizer)
    data_iter = iter(dataloader)
    first_batch = next(data_iter)
    print(f"\nFirst batch:")
    print(f"  Inputs  : {first_batch[0]}")
    print(f"  Targets : {first_batch[1]}")
