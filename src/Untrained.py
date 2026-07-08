import os
from dotenv import load_dotenv
from datasets import load_dataset, DatasetDict, Dataset
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer)
from peft import PeftModel, PeftConfig, get_peft_model, LoraConfig
from huggingface_hub import login
import evaluate
import torch
import numpy as np


def setup():
    load_dotenv()
    login(token=os.getenv('HF_TOKEN'))


def load_data():
    dataset = load_dataset('shawhin/imdb-truncated')
    print(dataset)

    # display % of training data with label=1
    print(np.array(dataset['train']['label']).sum()/len(dataset['train']['label']))

    return dataset


def load_model(model_checkpoint):
    # define label maps
    id2label = {0: "Negative", 1: "Positive"}
    label2id = {"Negative":0, "Positive":1}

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


def tokenize_dataset(dataset, tokenizer):
    def tokenize_function(examples):
        # extract text
        text = examples["text"]

        #tokenize and truncate text
        tokenizer.truncation_side = "left"
        tokenized_inputs = tokenizer(
            text,
            return_tensors="np",
            truncation=True,
            max_length=512
        )

        return tokenized_inputs

    # tokenize training and validation datasets
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    return tokenized_dataset

# define an evaluation function to pass into trainer later
def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=1)

    # import accuracy evaluation metric
    accuracy = evaluate.load("accuracy")

    return {"accuracy": accuracy.compute(predictions=predictions, references=labels)}

def predict_examples(model, tokenizer):
    # define list of examples
    text_list = ["It was good.", "Not a fan, don't recommed.", "Better than the first one.", "This is not worth watching even once.", "This one is a pass."]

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
    # load the model from the local baseModels directory
    model_checkpoint = os.path.join("../baseModels", "distilbert-base-uncased")

    setup()
    model, tokenizer = load_model(model_checkpoint)

    # predict on example texts with untrained model
    predict_examples(model, tokenizer)


if __name__ == '__main__':
    main()

