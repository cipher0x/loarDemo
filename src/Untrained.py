import os
from dotenv import load_dotenv
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification)
from huggingface_hub import login
import torch

# project root (parent of this src directory)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup():
    load_dotenv()
    login(token=os.getenv('HF_TOKEN'))


def load_model(model_name):
    # define label maps
    id2label = {0: "Negative", 1: "Positive"}
    label2id = {"Negative":0, "Positive":1}

    # load the model from the local baseModels directory
    model_checkpoint = os.path.join(PROJECT_ROOT, "baseModels", model_name)

    # generate classification model from model_checkpoint
    model = AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint, num_labels=2, id2label=id2label, label2id=label2id)
    print(model)

    # create tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, add_prefix_space=True)

    # add pad token if none exists
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(len(tokenizer))

    return model, tokenizer


def load_inputs():
    # load list of inputs from data file
    input_path = os.path.join(PROJECT_ROOT, "data", "input.txt")
    with open(input_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def predict_inputs(model, tokenizer):
    # load list of inputs
    text_list = load_inputs()

    id2label = model.config.id2label

    print("Untrained model predictions:")
    print("----------------------------")
    for text in text_list:
        # tokenize text
        inputs = tokenizer.encode(text, return_tensors="pt")
        # compute logits
        logits = model(inputs).logits
        # convert logits to label
        predictions = torch.argmax(logits)

        print(text + " - " + id2label[predictions.tolist()])


def main():
    model_name = "distilbert-base-uncased"

    setup()
    model, tokenizer = load_model(model_name)

    # predict on input texts with untrained model
    predict_inputs(model, tokenizer)


if __name__ == '__main__':
    main()

