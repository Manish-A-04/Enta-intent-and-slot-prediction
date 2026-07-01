import json
import sentencepiece as spm

def train_tokenizer(corpus_path, model_prefix, vocab_size=16000):
    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type="bpe",
        pad_id=0, bos_id=1, eos_id=2, unk_id=3,
        bos_piece="[CLS]", eos_piece="[SEP]",
        pad_piece="[PAD]", unk_piece="[UNK]",
        shuffle_input_sentence=True,
        normalization_rule_name="nmt_nfkc",
    )
    print(f"Tokenizer trained. Model: {model_prefix}.model")

def build_intent_label_map(dataset_dict, save_path):
    feature = dataset_dict["train"].features["intent"]
    label_map = {str(i): feature.int2str(i) for i in range(feature.num_classes)}
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    return label_map

class BilingualTokenizer:
    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self.pad_id = self.sp.pad_id()
        self.cls_id = self.sp.bos_id()
        self.vocab_size = self.sp.get_piece_size()

    def encode_with_word_ids(self, words, max_length):
        subword_ids = [self.cls_id]
        word_ids = [-1]
        for word_idx, word in enumerate(words):
            pieces = self.sp.encode(word, out_type=int)
            subword_ids.extend(pieces)
            word_ids.extend([word_idx] * len(pieces))
        subword_ids = subword_ids[:max_length]
        word_ids = word_ids[:max_length]
        pad_len = max_length - len(subword_ids)
        attn_mask = [1] * len(subword_ids) + [0] * pad_len
        subword_ids = subword_ids + [self.pad_id] * pad_len
        word_ids = word_ids + [-1] * pad_len
        return {
            "input_ids": subword_ids,
            "attention_mask": attn_mask,
            "word_ids": word_ids,
        }
