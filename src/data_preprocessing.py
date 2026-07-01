from src.tokenizer_builder import BilingualTokenizer
from src.slot_parser import parse_annot_to_bio

def align_bio_to_subwords(word_bio_ids, word_ids, ignore_index=-100):
    subword_labels = []
    prev_word_id = None
    for word_id in word_ids:
        if word_id == -1:
            subword_labels.append(ignore_index)
        elif word_id != prev_word_id:
            label = word_bio_ids[word_id] if word_id < len(word_bio_ids) else ignore_index
            subword_labels.append(label)
        else:
            subword_labels.append(ignore_index)
        prev_word_id = word_id
    return subword_labels

def preprocess_dataset(dataset_dict, tokenizer, label2id, max_length=64, save_path="data/processed"):
    def process_batch(batch):
        all_input_ids = []
        all_attn_masks = []
        all_slot_labels = []
        for words, annot_utt in zip(batch["tokens"], batch["annot_utt"]):
            enc = tokenizer.encode_with_word_ids(words, max_length)
            bio_word = parse_annot_to_bio(annot_utt, words, label2id)
            bio_sub = align_bio_to_subwords(bio_word, enc["word_ids"])
            all_input_ids.append(enc["input_ids"])
            all_attn_masks.append(enc["attention_mask"])
            all_slot_labels.append(bio_sub)
        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attn_masks,
            "intent_labels": batch["intent"],
            "slot_labels": all_slot_labels,
            "language": batch["language"],
        }
    tokenized = dataset_dict.map(
        process_batch,
        batched=True,
        batch_size=256,
        remove_columns=["utt", "tokens", "annot_utt", "intent", "scenario"],
        keep_in_memory=True
    )
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "intent_labels", "slot_labels", "language"]
    )
    tokenized.save_to_disk(save_path)
    return tokenized
