"""Run the validation-selected fine-tuned mBERT checkpoint locally."""
from pathlib import Path


class BertQuestionClassifier:
    def __init__(self, checkpoint):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        checkpoint = Path(checkpoint)
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(f"Missing mBERT checkpoint: {checkpoint}")
        # CPU inference avoids relying on CUDA/MPS availability on the user's Mac.
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True).eval()

    def predict(self, texts):
        inputs = self.tokenizer(list(texts), padding=True, truncation=True,
                                max_length=128, return_tensors="pt")
        with self.torch.inference_mode():
            ids = self.model(**inputs).logits.argmax(dim=-1).tolist()
        return [self.model.config.id2label[i] for i in ids]
