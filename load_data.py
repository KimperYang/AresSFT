from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("Salesforce/APIGen-MT-5k", split="train")

print(ds[0])

