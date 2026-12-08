import torch
from torch.utils.data import Dataset, DataLoader, random_split
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from app.llm import format_prompt

NUM_EXAMPLES = 1500
MAX_SCAN = 30000
MAX_LEN = 160
BATCH_SIZE = 8
EPOCHS = 1
LR = 5e-5
SAVE_PATH = "app/llm_model"
device = "cpu"

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
tokenizer.pad_token = tokenizer.eos_token


def get_examples():
    data = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    examples = []
    for i, row in enumerate(data):
        if i >= MAX_SCAN or len(examples) >= NUM_EXAMPLES:
            break
        prompt = row["prompt"]
        if prompt.count("Human:") != 1:
            continue
        question = prompt.replace("\n\nHuman: ", "").replace("\n\nAssistant: ", "").strip()
        best = min(row["answers"], key=lambda a: a["rank"])
        answer = best["answer"].strip()
        if len(question) > 250 or len(answer) > 400:
            continue
        examples.append((question, answer))
    print("Found", len(examples), "examples")
    return examples


class QADataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        question, answer = self.examples[idx]
        text = format_prompt(question) + " " + answer + tokenizer.eos_token
        enc = tokenizer(text, truncation=True, max_length=MAX_LEN,
                        padding="max_length", return_tensors="pt")
        input_ids = enc.input_ids[0]
        attention_mask = enc.attention_mask[0]
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return input_ids, attention_mask, labels


examples = get_examples()

test_size = max(1, len(examples) // 10)
with open("app/rl_questions.txt", "w") as f:
    for question, answer in examples[-test_size:]:
        f.write(question.replace("\n", " ") + "\n")

dataset = QADataset(examples)
train_data, test_data = random_split(dataset, [len(dataset) - test_size, test_size])
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


def test_loss():
    model.eval()
    total = 0
    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            out = model(input_ids, attention_mask=attention_mask, labels=labels)
            total += out.loss.item()
    model.train()
    return total / len(test_loader)


print("Test loss before:", test_loss())
model.train()
for epoch in range(EPOCHS):
    for step, (input_ids, attention_mask, labels) in enumerate(train_loader):
        out = model(input_ids, attention_mask=attention_mask, labels=labels)
        optimizer.zero_grad()
        out.loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print("epoch", epoch, "step", step, "of", len(train_loader), "loss", out.loss.item())
print("Test loss after:", test_loss())

model.half().save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print("Saved to", SAVE_PATH)
