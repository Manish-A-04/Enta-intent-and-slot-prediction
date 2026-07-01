import random
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_from_disk

class JointNLUDataset(Dataset):
    def __init__(self, hf_dataset, token_dropout_prob=0.0, token_shuffle_prob=0.0, unk_id=3):
        self.dataset = hf_dataset
        self.token_dropout_prob = token_dropout_prob
        self.token_shuffle_prob = token_shuffle_prob
        self.unk_id = unk_id

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        input_ids = item["input_ids"].clone()
        slot_labels = item["slot_labels"].clone()
        if self.token_dropout_prob > 0 or self.token_shuffle_prob > 0:
            seq_len = (item["attention_mask"] == 1).sum().item()
            if self.token_dropout_prob > 0:
                for i in range(1, seq_len - 1):
                    if random.random() < self.token_dropout_prob:
                        input_ids[i] = self.unk_id
            if self.token_shuffle_prob > 0:
                for i in range(1, seq_len - 2):
                    if random.random() < self.token_shuffle_prob:
                        if slot_labels[i] == slot_labels[i+1]:
                            input_ids[i], input_ids[i+1] = input_ids[i+1], input_ids[i]
        return {
            "input_ids": input_ids,
            "attention_mask": item["attention_mask"],
            "language": item["language"],
            "intent_labels": item["intent_labels"],
            "slot_labels": slot_labels
        }

def get_dataloaders(processed_dir, train_batch_size, eval_batch_size, token_dropout_prob=0.0, token_shuffle_prob=0.0, num_workers=0):
    dataset_dict = load_from_disk(processed_dir)
    train_ds = JointNLUDataset(dataset_dict["train"], token_dropout_prob, token_shuffle_prob)
    val_ds = JointNLUDataset(dataset_dict["validation"])
    test_ds = JointNLUDataset(dataset_dict["test"])
    train_dl = DataLoader(train_ds, batch_size=train_batch_size, shuffle=True, num_workers=num_workers)
    val_dl = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers)
    test_dl = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers)
    return train_dl, val_dl, test_dl
