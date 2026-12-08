import os
import re
import random
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from app.llm import format_prompt

START = "great question"
END = "let me know if you have any other questions"

STEPS = 150
SAMPLES = 8
MAX_NEW_TOKENS = 60
LR = 1e-5
device = "cpu"

tokenizer = AutoTokenizer.from_pretrained("app/llm_model")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("app/llm_model", torch_dtype=torch.float32)
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

if os.path.exists("app/rl_questions.txt"):
    questions = [line.strip() for line in open("app/rl_questions.txt") if line.strip()]
else:
    questions = ["What is the capital of France?", "Who wrote Romeo and Juliet?"]


def clean_words(text):
    return re.sub(r"[^a-z\s]", "", text.lower()).split()


def get_reward(text):
    words = clean_words(text)
    joined = " ".join(words)
    start_words = START.split()
    end_words = END.split()
    reward = 0
    for i in range(len(start_words)):
        if i < len(words) and words[i] == start_words[i]:
            reward += 1
        else:
            break
    for i in range(1, len(end_words) + 1):
        if i <= len(words) and words[-i] == end_words[-i]:
            reward += 1
        else:
            break
    for w in set(start_words + end_words):
        if w in words:
            reward += 0.25
    if END in joined:
        reward += 3
    if joined.startswith(START) and joined.endswith(END):
        reward += 10
    return reward


def sample_answers(question, n):
    inputs = tokenizer(format_prompt(question), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            top_k=50,
            max_new_tokens=MAX_NEW_TOKENS,
            num_return_sequences=n,
            pad_token_id=tokenizer.eos_token_id,
        )
    return inputs.input_ids.shape[1], out


def evaluate(questions_to_test):
    model.eval()
    rewards = []
    full = 0
    shown = []
    for question in questions_to_test:
        prompt_len, out = sample_answers(question, 4)
        texts = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        for text in texts:
            r = get_reward(text)
            rewards.append(r)
            if r >= 10:
                full += 1
        shown.append((question, texts[0].strip()))
    model.train()
    return sum(rewards) / len(rewards), full / len(rewards), shown


test_questions = questions[:5]
before_reward, before_full, before_shown = evaluate(test_questions)
print("BEFORE: average reward", before_reward, "full format", before_full)

log = []
model.train()
for step in range(STEPS):
    question = random.choice(questions)

    model.eval()
    prompt_len, out = sample_answers(question, SAMPLES)
    model.train()
    generated = out[:, prompt_len:]

    texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
    rewards = torch.tensor([get_reward(t) for t in texts], dtype=torch.float)
    baseline = rewards.mean()

    logits = model(out).logits[:, prompt_len - 1 : -1]
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(2, generated.unsqueeze(-1)).squeeze(-1)

    is_eos = (generated == tokenizer.eos_token_id).long()
    mask = ((is_eos.cumsum(dim=1) - is_eos) == 0).float()
    seq_log_prob = (token_log_probs * mask).sum(dim=1)

    loss = -((rewards - baseline) * seq_log_prob).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    log.append(rewards.mean().item())
    if step % 10 == 0:
        print("step", step, "average reward", rewards.mean().item())

after_reward, after_full, after_shown = evaluate(test_questions)
print("AFTER: average reward", after_reward, "full format", after_full)

with open("rl_log.csv", "w") as f:
    f.write("step,average_reward\n")
    for i, r in enumerate(log):
        f.write(str(i) + "," + str(r) + "\n")

with open("rl_results.txt", "w") as f:
    f.write("BEFORE RL: average reward " + str(before_reward) + ", full format " + str(before_full) + "\n")
    for q, a in before_shown:
        f.write("Q: " + q + "\nA: " + a + "\n\n")
    f.write("AFTER RL: average reward " + str(after_reward) + ", full format " + str(after_full) + "\n")
    for q, a in after_shown:
        f.write("Q: " + q + "\nA: " + a + "\n\n")

smooth = []
for i in range(len(log)):
    part = log[max(0, i - 9) : i + 1]
    smooth.append(sum(part) / len(part))
plt.plot(log, alpha=0.3, label="reward per step")
plt.plot(smooth, label="average of last 10 steps")
plt.xlabel("training step")
plt.ylabel("average reward")
plt.title("RL post-training: format reward")
plt.legend()
plt.savefig("reward_curve.png", dpi=150)

model.half().save_pretrained("app/rl_model")
tokenizer.save_pretrained("app/rl_model")
print("Saved to app/rl_model")
