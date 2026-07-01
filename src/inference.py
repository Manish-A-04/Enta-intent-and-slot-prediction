import json
import torch
from src.tokenizer_builder import BilingualTokenizer
from src.model.joint_nlu import JointNLU

class JointNLUPipeline:
    def __init__(self, model_path, tokenizer_path, intent_label_path, slot_label_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = BilingualTokenizer(tokenizer_path)
        self.model = self._load_model(model_path)
        with open(intent_label_path) as f:
            self.id2intent = json.load(f)
        with open(slot_label_path) as f:
            self.id2slot = {str(v): k for k, v in json.load(f).items()}

    def _load_model(self, path):
        cfg = torch.load(f"{path}/config.pt", map_location=self.device)
        model = JointNLU(cfg)
        model.load_state_dict(torch.load(f"{path}/weights.pt", map_location=self.device))
        return model.to(self.device).eval()

    def predict(self, text, top_k=3):
        words = text.strip().split()
        enc = self.tokenizer.encode_with_word_ids(words, max_length=64)
        input_ids = torch.tensor([enc["input_ids"]], device=self.device)
        attn_mask = torch.tensor([enc["attention_mask"]], device=self.device)
        lang_id = torch.tensor([self._detect_lang(text)], device=self.device)
        with torch.no_grad():
            out = self.model(input_ids, attn_mask, lang_id)
        probs = torch.softmax(out["intent_logits"][0], dim=-1)
        top_vals, top_idx = torch.topk(probs, k=min(top_k, probs.size(0)))
        intent_result = {
            "label": self.id2intent[str(top_idx[0].item())],
            "confidence": round(top_vals[0].item(), 4),
            "top_3": [{"label": self.id2intent[str(i.item())], "confidence": round(v.item(), 4)} for i, v in zip(top_idx, top_vals)]
        }
        dummy_slot_labels = []
        prev_word_id = None
        for wid in enc["word_ids"]:
            if wid == -1:
                dummy_slot_labels.append(-100)
            elif wid != prev_word_id:
                dummy_slot_labels.append(0)
            else:
                dummy_slot_labels.append(-100)
            prev_word_id = wid
        dummy_slot_labels_tensor = torch.tensor([dummy_slot_labels], device=self.device)
        crf_tag_ids = self.model.decode_slots(
            slot_emissions=out["slot_logits"],
            attention_mask=attn_mask,
            slot_labels=dummy_slot_labels_tensor
        )[0]
        slot_tags = self._align_to_words(crf_tag_ids, words)
        slots = self._bio_to_spans(slot_tags, words)
        return {
            "text": text,
            "language": "ta" if lang_id.item() == 1 else "en",
            "intent": intent_result,
            "slots": slots
        }

    def _detect_lang(self, text):
        n = sum(1 for c in text if '\u0B80' <= c <= '\u0BFF')
        return 1 if n / max(len(text), 1) > 0.1 else 0

    def _align_to_words(self, slot_ids, words):
        return [self.id2slot.get(str(tid), "O") for tid in slot_ids]

    def _bio_to_spans(self, bio_tags, words):
        spans = []
        i = 0
        while i < len(bio_tags):
            if bio_tags[i].startswith("B-"):
                slot_type = bio_tags[i][2:]
                j = i + 1
                while j < len(bio_tags) and bio_tags[j] == f"I-{slot_type}":
                    j += 1
                spans.append({
                    "slot": slot_type,
                    "value": " ".join(words[i:j]),
                    "start_word": i,
                    "end_word": j - 1
                })
                i = j
            else:
                i += 1
        return spans
