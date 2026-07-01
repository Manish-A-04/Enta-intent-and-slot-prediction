from datasets import load_dataset, concatenate_datasets, DatasetDict

COLUMNS = ["utt", "intent", "annot_utt", "tokens", "scenario"]

def load_massive_bilingual(cache_dir):
    en = load_dataset("AmazonScience/massive", "en-US", cache_dir=cache_dir, trust_remote_code=True)
    ta = load_dataset("AmazonScience/massive", "ta-IN", cache_dir=cache_dir, trust_remote_code=True)
    en = en.map(lambda x: {"language": 0, "tokens": x["utt"].split()}, keep_in_memory=True)
    ta = ta.map(lambda x: {"language": 1, "tokens": x["utt"].split()}, keep_in_memory=True)
    combined = DatasetDict({
        split: concatenate_datasets([
            en[split].select_columns(COLUMNS + ["language"]),
            ta[split].select_columns(COLUMNS + ["language"])
        ]).shuffle(seed=42) if split == "train" else
        concatenate_datasets([
            en[split].select_columns(COLUMNS + ["language"]),
            ta[split].select_columns(COLUMNS + ["language"])
        ])
        for split in ["train", "validation", "test"]
    })
    return combined

def extract_corpus(dataset_dict, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for row in dataset_dict["train"]:
            f.write(row["utt"].strip() + "\n")
