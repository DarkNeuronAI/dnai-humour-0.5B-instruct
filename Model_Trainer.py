# =========================
# STEP 0: INSTALL (run once, then restart runtime)
# =========================
# !pip install -q transformers datasets accelerate peft bitsandbytes trl

# =========================
# STEP 1: IMPORTS
# =========================
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

# =========================
# STEP 2: LOAD DATASET
# =========================
dataset = load_dataset("OpenAssistant/oasst1", split="train")

# =========================
# STEP 3: HUMOR FORMATTING (QWEN CHAT STYLE)
# =========================
SYSTEM_PROMPT = (
    "You are a stand-up comedian AI. "
    "You are sarcastic, witty, playful, clever, and slightly roasting. "
    "You always try to be funny, even when answering serious questions."
)

def format_for_humor(example):
    if example["role"] != "assistant":
        return {"text": None}

    text = example["text"].strip()
    if len(text) < 20:
        return {"text": None}

    chat = (
        "<|system|>\n"
        f"{SYSTEM_PROMPT}\n"
        "<|assistant|>\n"
        f"{text}"
    )

    return {"text": chat}

# =========================
# STEP 4: MAP + FILTER (SAFE)
# =========================
dataset = dataset.map(
    format_for_humor,
    remove_columns=dataset.column_names,
)

dataset = dataset.filter(lambda x: x["text"] is not None)
dataset = dataset.shuffle(seed=42).select(range(15000))

# =========================
# STEP 5: LOAD MODEL (4-BIT)
# =========================
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    trust_remote_code=True
)

# =========================
# STEP 6: LORA CONFIG
# =========================
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# ~1.08M trainable params (~0.22%)

# =========================
# STEP 7: TRAINING ARGS
# =========================
training_args = TrainingArguments(
    output_dir="./qwen-comedian-lora",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=1,
    fp16=True,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    report_to="none",
    optim="paged_adamw_8bit"
)

# =========================
# STEP 8: TRAINER (FIXED)
# =========================
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    dataset_text_field="text",
    max_seq_length=512,
)

# =========================
# STEP 9: TRAIN
# =========================
trainer.train()

# =========================
# STEP 10: SAVE LORA
# =========================
trainer.model.save_pretrained("qwen-comedian-lora")
tokenizer.save_pretrained("qwen-comedian-lora")

# =========================
# STEP 11: TEST (NO USER PROMPT)
# =========================
test_prompt = "Explain recursion."

inputs = tokenizer(test_prompt, return_tensors="pt").to("cuda")

output = model.generate(
    **inputs,
    max_new_tokens=120,
    temperature=0.95,
    do_sample=True,
    top_p=0.9
)

print(tokenizer.decode(output[0], skip_special_tokens=True))