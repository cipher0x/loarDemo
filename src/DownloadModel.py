import os
from dotenv import load_dotenv
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import login


def setup():
    load_dotenv()
    token = os.getenv('HF_TOKEN')
    if token:
        login(token=token)


def download_model(model_checkpoint, save_dir):
    # download the model and tokenizer from the Hugging Face Hub
    model = AutoModel.from_pretrained(model_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    # save the model and tokenizer locally
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Model downloaded and saved to: {save_dir}")


def download_dataset(dataset_name, save_dir):
    # download the dataset from the Hugging Face Hub
    dataset = load_dataset(dataset_name)

    # save the dataset locally
    dataset.save_to_disk(save_dir)
    print(f"Dataset downloaded and saved to: {save_dir}")


def main():
    model_checkpoint = 'distilbert-base-uncased'
    save_dir = os.path.join("../baseModels", model_checkpoint)

    dataset_name = 'shawhin/imdb-truncated'
    dataset_dir = os.path.join("../data", "imdb-truncated")

    setup()
    download_model(model_checkpoint, save_dir)
    download_dataset(dataset_name, dataset_dir)


if __name__ == '__main__':
    main()
