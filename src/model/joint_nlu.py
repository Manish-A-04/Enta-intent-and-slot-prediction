import torch
import torch.nn as nn
from torchcrf import CRF
from .embeddings import InputEmbedding
from .encoder_block import TransformerEncoderBlock

class JointNLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["d_model"]
        self.embedding = InputEmbedding(
            vocab_size=cfg["vocab_size"],
            d_model=d,
            max_seq_len=cfg["max_seq_len"],
            num_languages=cfg["num_lang"],
            dropout=cfg["dropout"]
        )
        dpr = [x.item() for x in torch.linspace(0, cfg.get("drop_path_rate", 0.0), cfg["num_layers"])]
        self.encoder = nn.ModuleList([
            TransformerEncoderBlock(d, cfg["num_heads"], cfg["d_ff"], cfg["dropout"], cfg["attn_dropout"], drop_path_rate=dpr[i])
            for i in range(cfg["num_layers"])
        ])
        self.encoder_norm = nn.LayerNorm(d)
        self.intent_encoder = TransformerEncoderBlock(
            d, cfg["num_heads"], cfg["d_ff"], cfg["dropout"], cfg["attn_dropout"], drop_path_rate=0.0
        )
        self.slot_encoder = TransformerEncoderBlock(
            d, cfg["num_heads"], cfg["d_ff"], cfg["dropout"], cfg["attn_dropout"], drop_path_rate=0.0
        )
        self.intent_enc_norm = nn.LayerNorm(d)
        self.slot_enc_norm = nn.LayerNorm(d)
        self.pool_attn = nn.Linear(d, 1, bias=False)
        self.intent_head = nn.Sequential(
            nn.Dropout(cfg["dropout"]),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.LayerNorm(d // 2),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(d // 2, cfg["num_intent_classes"])
        )
        self.intent_gate = nn.Sequential(
            nn.Linear(cfg["num_intent_classes"], d),
            nn.Tanh()
        )
        slot_dp = cfg.get("slot_dropout", 0.10)
        self.slot_head = nn.Sequential(
            nn.Dropout(cfg["dropout"]),
            nn.Linear(d, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Dropout(slot_dp),
            nn.Linear(d, cfg["num_slot_classes"])
        )
        self.crf = CRF(cfg["num_slot_classes"], batch_first=True)
        self.intent_loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
        self.intent_loss_weight = cfg["intent_loss_weight"]
        self.slot_loss_weight = cfg["slot_loss_weight"]
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
        nn.init.normal_(self.pool_attn.weight, mean=0.0, std=0.02)

    def init_crf_transitions(self, id2slot):
        K = self.crf.num_tags
        with torch.no_grad():
            for from_id in range(K):
                from_label = id2slot.get(str(from_id), "O")
                for to_id in range(K):
                    to_label = id2slot.get(str(to_id), "O")
                    if self._invalid_bio_transition(from_label, to_label):
                        self.crf.transitions[from_id, to_id] = -10.0
            for to_id in range(K):
                if id2slot.get(str(to_id), "O").startswith("I-"):
                    self.crf.start_transitions[to_id] = -10.0

    @staticmethod
    def _invalid_bio_transition(from_label, to_label):
        if not to_label.startswith("I-"):
            return False
        to_type = to_label[2:]
        if from_label.startswith("B-") or from_label.startswith("I-"):
            return from_label[2:] != to_type
        return True

    def _attention_pool(self, x, attention_mask):
        scores = self.pool_attn(x).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, float("-inf"))
        attn_w = torch.softmax(scores, dim=-1)
        attn_w = torch.nan_to_num(attn_w, nan=0.0)
        return (attn_w.unsqueeze(-1) * x).sum(dim=1)

    @staticmethod
    def _build_crf_mask(attention_mask, slot_labels):
        return (attention_mask == 1) & (slot_labels != -100)

    def forward(self, input_ids, attention_mask, language_ids, intent_labels=None, slot_labels=None):
        x = self.embedding(input_ids, language_ids)
        for layer in self.encoder:
            x = layer(x, attention_mask)
        x = self.encoder_norm(x)
        x_intent = self.intent_enc_norm(self.intent_encoder(x, attention_mask))
        x_slot = self.slot_enc_norm(self.slot_encoder(x, attention_mask))
        pooled = self._attention_pool(x_intent, attention_mask)
        intent_logits = self.intent_head(pooled)
        intent_probs = torch.softmax(intent_logits, dim=-1)
        gate = self.intent_gate(intent_probs)
        x_gated = x_slot + gate.unsqueeze(1)
        slot_emissions = self.slot_head(x_gated)
        total_loss, intent_loss, slot_loss = None, None, None
        if intent_labels is not None and slot_labels is not None:
            intent_loss = self.intent_loss_fn(intent_logits, intent_labels)
            emissions_crf = slot_emissions[:, 1:, :]
            labels_crf = slot_labels[:, 1:]
            mask_crf = self._build_crf_mask(attention_mask[:, 1:], labels_crf)
            safe_labels = labels_crf.clone()
            safe_labels[~mask_crf] = 0
            n_valid = mask_crf.float().sum().clamp(min=1.0)
            slot_loss = -self.crf(emissions_crf, safe_labels, mask=mask_crf, reduction="sum") / n_valid
            total_loss = (self.intent_loss_weight * intent_loss + self.slot_loss_weight * slot_loss)
        return {
            "total_loss": total_loss,
            "intent_loss": intent_loss,
            "slot_loss": slot_loss,
            "intent_logits": intent_logits,
            "slot_logits": slot_emissions,
        }

    def decode_slots(self, slot_emissions, attention_mask, slot_labels=None):
        emissions_crf = slot_emissions[:, 1:, :]
        mask_crf = attention_mask[:, 1:].bool()
        if slot_labels is not None:
            mask_crf = self._build_crf_mask(attention_mask[:, 1:], slot_labels[:, 1:])
        return self.crf.decode(emissions_crf, mask=mask_crf)
