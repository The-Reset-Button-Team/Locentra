from pathlib import Path


class LocalGenerator:
    """Small wrapper around a locally downloaded causal LM; never downloads at runtime."""
    def __init__(self, model_path: str | Path):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Local generation model not found: {path}. Download/configure it before offline use."
            )
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError("Install transformers and torch using requirements-rag.txt") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 180) -> str:
        import torch
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                         do_sample=False, pad_token_id=(self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else self.tokenizer.pad_token_id))
        generated = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


def hypothetical_document(query: str, generator: LocalGenerator) -> str:
    prompt = (
        "Write a short factual passage that would likely answer the information retrieval query. "
        "Do not mention that it is hypothetical. Do not invent citations.\n"
        f"Query: {query}\nPassage:"
    )
    return generator.generate(prompt, max_new_tokens=160)


def generate_hypothetical_document(query: str, model_path: str | Path) -> str:
    return hypothetical_document(query, LocalGenerator(model_path))
