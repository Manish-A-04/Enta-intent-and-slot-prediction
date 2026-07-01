import json
import torch
from seqeval.metrics import f1_score as seqeval_f1
from sklearn.metrics import accuracy_score, f1_score

def get_evaluator(id2slot):
    def evaluate(model, dataloader, device):
        model.eval()
        intent_preds = []
        intent_labels = []
        slot_preds_all = []
        slot_labels_all = []
        lang_ids_all = []
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                language_ids = batch["language"].to(device)
                s_true = batch["slot_labels"]
                out = model(input_ids=input_ids, attention_mask=attention_mask, language_ids=language_ids)
                i_pred = out["intent_logits"].argmax(-1).cpu().tolist()
                intent_preds.extend(i_pred)
                intent_labels.extend(batch["intent_labels"].tolist())
                crf_sequences = model.decode_slots(slot_emissions=out["slot_logits"], attention_mask=attention_mask, slot_labels=s_true.to(device))
                for b in range(s_true.shape[0]):
                    true_seq = []
                    for t in range(s_true.shape[1]):
                        lbl = s_true[b, t].item()
                        if lbl == -100:
                            continue
                        true_seq.append(id2slot.get(str(lbl), "O"))
                    pred_seq = [id2slot.get(str(tag), "O") for tag in crf_sequences[b]]
                    min_len = min(len(pred_seq), len(true_seq))
                    slot_preds_all.append(pred_seq[:min_len])
                    slot_labels_all.append(true_seq[:min_len])
                lang_ids_all.extend(batch["language"].tolist())
        results = {
            "intent": {
                "accuracy": accuracy_score(intent_labels, intent_preds),
                "f1_macro": f1_score(intent_labels, intent_preds, average="macro"),
                "f1_weighted": f1_score(intent_labels, intent_preds, average="weighted"),
            },
            "slot": {
                "span_f1": seqeval_f1(slot_labels_all, slot_preds_all),
            }
        }
        for lid, lname in [(0, "en"), (1, "ta")]:
            idx = [i for i, l in enumerate(lang_ids_all) if l == lid]
            if not idx:
                continue
            results[f"intent_{lname}"] = {
                "accuracy": accuracy_score([intent_labels[i] for i in idx], [intent_preds[i] for i in idx])
            }
            results[f"slot_{lname}"] = {
                "span_f1": seqeval_f1([slot_labels_all[i] for i in idx], [slot_preds_all[i] for i in idx])
            }
        return results
    return evaluate
