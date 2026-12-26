"""Minimal inference helper for the Persian QLoRA sentiment adapter."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_MODEL = "erfan86/persian-sentiment-qwen-lora"
LABELS = ("مثبت", "منفی", "خنثی")


class PersianSentiment:
    def __init__(self, adapter_name=ADAPTER_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL, quantization_config=config, device_map="auto"
            )
        else:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL, torch_dtype=torch.float32
            )

        self.model = PeftModel.from_pretrained(base, adapter_name)
        self.model.eval()

    @staticmethod
    def _parse_label(text):
        for label in LABELS:
            if label in text.strip():
                return label
        return "نامشخص"

    def predict(self, text):
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")
        if not text.strip():
            raise ValueError("Input text cannot be empty.")

        prompt = (
            "احساسات متن زیر را تحلیل کن. "
            "فقط یکی از این سه برچسب را خروجی بده: مثبت، منفی، خنثی.\n\n"
            f"نظر: {text}\nاحساس:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        device = self.model.get_input_embeddings().weight.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=8, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return self._parse_label(decoded)


if __name__ == "__main__":
    classifier = PersianSentiment()
    print("Persian Sentiment Analysis — type 'exit' to quit.")
    while True:
        text = input("\nPersian text: ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        try:
            print("Sentiment:", classifier.predict(text))
        except (TypeError, ValueError) as error:
            print("Error:", error)
