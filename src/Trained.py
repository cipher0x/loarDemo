import os
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from huggingface_hub import login
import torch


def setup():
    load_dotenv()
    token = os.getenv('HF_TOKEN')
    if token:
        login(token=token)


def load_trained_model(base_checkpoint, adapter_dir):
    # define label maps
    id2label = {0: "Negative", 1: "Positive"}
    label2id = {"Negative": 0, "Positive": 1}

    # load the base model, then apply the saved LoRA adapter
    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_checkpoint, num_labels=2, id2label=id2label, label2id=label2id)
    model = PeftModel.from_pretrained(base_model, adapter_dir)

    # load the tokenizer saved alongside the adapter
    tokenizer = AutoTokenizer.from_pretrained(base_checkpoint)

    return model, tokenizer


def predict_examples(model, tokenizer, device):
    text_list = ["It was good.", "Not a fan, don't recommed.", "Better than the first one.", "This is not worth watching even once.", "This one is a pass."]
    id2label = model.config.id2label

    print("Trained model predictions:")
    print("--------------------------")
    for text in text_list:
        inputs = tokenizer.encode(text, return_tensors="pt").to(device)

        logits = model(inputs).logits
        predictions = torch.max(logits, 1).indices

        print(text + " - " + id2label[predictions.tolist()[0]])


def main():
    base_checkpoint = os.path.join("../baseModels", "distilbert-base-uncased")
    adapter_dir = os.path.join("../lora", "distilbert-base-uncased")

    setup()
    model, tokenizer = load_trained_model(base_checkpoint, adapter_dir)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)

    predict_examples(model, tokenizer, device)


if __name__ == '__main__':
    main()
