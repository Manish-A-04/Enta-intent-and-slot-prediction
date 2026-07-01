import json
import re

def build_slot_label_map(dataset_dict, save_path):
    slot_types = set()
    pattern = re.compile(r'\[(\w+)\s*:')
    for split in dataset_dict.values():
        for row in split:
            for match in pattern.finditer(row["annot_utt"]):
                slot_types.add(match.group(1))
    slot_types = sorted(slot_types)
    labels = ["O"]
    for slot in slot_types:
        labels.append(f"B-{slot}")
        labels.append(f"I-{slot}")
    label2id = {l: i for i, l in enumerate(labels)}
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=2, ensure_ascii=False)
    return labels, label2id

def parse_annot_to_bio(annot_utt, tokens, label2id):
    slot_pattern = re.compile(r'\[(\w+)\s*:\s*(.+?)\]')
    slots = [(m.group(1), m.group(2).strip()) for m in slot_pattern.finditer(annot_utt)]
    plain = slot_pattern.sub(lambda m: m.group(2).strip(), annot_utt)
    bio_tags = ["O"] * len(tokens)
    plain_words = plain.lower().split()
    for slot_name, slot_value in slots:
        slot_words = slot_value.lower().split()
        n = len(slot_words)
        for i in range(len(plain_words) - n + 1):
            if plain_words[i:i+n] == slot_words:
                if i < len(tokens):
                    bio_tags[i] = f"B-{slot_name}"
                    for j in range(1, n):
                        if i+j < len(tokens):
                            bio_tags[i+j] = f"I-{slot_name}"
                break
    return [label2id.get(t, label2id["O"]) for t in bio_tags]
