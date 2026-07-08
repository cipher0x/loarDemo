import os
from dotenv import load_dotenv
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


def main():
    model_checkpoint = 'distilbert-base-uncased'
    save_dir = os.path.join("../baseModels", model_checkpoint)

    setup()
    download_model(model_checkpoint, save_dir)


if __name__ == '__main__':
    main()
