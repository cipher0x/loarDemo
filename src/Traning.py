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
    # model_checkpoint
    model_checkpoint = 'distilbert-base-uncased'

    setup()
    dataset = load_data()
    model, tokenizer = load_model(model_checkpoint)
    tokenized_dataset = tokenize_dataset(dataset, tokenizer)

    # create data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    peft_config = LoraConfig(task_type="SEQ_CLS",
                             r=4,
                             lora_alpha=32,
                             lora_dropout=0.01,
                             target_modules=['q_lin'],
                             modules_to_save=['pre_classifier', 'classifier'])

    peft_config

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # hyperparameters
    lr = 1e-3
    batch_size = 4
    num_epochs = 10

    # define training arguments
    training_args = TrainingArguments(
        output_dir= model_checkpoint + "-lora-text-classification",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    # creater trainer object
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator, # this will dynamically pad examples in each batch to be equal length
        compute_metrics=compute_metrics,
    )

    model.to('mps')  # MPS = Metal Performance Shaders, Apple Silicon GPU

    # train model
    trainer.train()

    # save the trained model (LoRA adapter) and tokenizer locally
    save_dir = os.path.join("../lora", model_checkpoint)
    trainer.model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Model saved to: {save_dir}")

if __name__ == '__main__':
    main()

