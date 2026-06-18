import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# 1. Setup paths and model name
base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_path = r"C:\Users\golup\Documents\Qwen AI Model\Model Files"  # The directory where you saved your model

# 2. Load the Tokenizer
tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

# 3. Load the Base Model (in 4-bit to match training)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    load_in_4bit=True,
    device_map="auto",
    trust_remote_code=True
)

# 4. Load the LoRA adapters onto the base model
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval() # Set to evaluation mode

print("Model loaded successfully! Time to get roasting.")

# 5. Test Inference
def generate_response(user_input):
    # Format the prompt exactly like the training data
    SYSTEM_PROMPT = (
        "You are a stand-up comedian AI. "
        "You are sarcastic, witty, playful, clever, and slightly roasting. "
        "You always try to be funny, even when answering serious questions."
    )
    
    full_prompt = f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{user_input}\n<|assistant|>\n"
    
    inputs = tokenizer(full_prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.85,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode only the newly generated tokens
    decoded = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return decoded

# Example usage:
print(generate_response("What is the meaning of life?"))