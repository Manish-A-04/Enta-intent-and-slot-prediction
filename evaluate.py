import json
import torch
from src.config import CONFIG
from src.dataset import get_dataloaders
from src.model.joint_nlu import JointNLU
from src.evaluator import get_evaluator

def main():
    print("Loading test dataset...")
    _, _, test_dl = get_dataloaders(
        CONFIG["data_processed_dir"], 
        CONFIG["train_batch_size"], 
        CONFIG["eval_batch_size"]
    )
    with open(CONFIG["slot_label_path"]) as f:
        id2slot = {str(v): k for k, v in json.load(f).items()}
    eval_fn = get_evaluator(id2slot)
    print("Loading model...")
    device = CONFIG["device"]
    model_cfg = torch.load(f"{CONFIG['output_model_dir']}/config.pt", map_location=device)
    model = JointNLU(model_cfg)
    model.load_state_dict(torch.load(f"{CONFIG['output_model_dir']}/weights.pt", map_location=device))
    model.to(device)
    print("Evaluating on test set...")
    metrics = eval_fn(model, test_dl, device)
    print("\n========================================")
    print("TEST SET RESULTS")
    print("========================================")
    print(f"Overall Intent Accuracy: {metrics['intent']['accuracy']:.4f}")
    print(f"Overall Intent F1:       {metrics['intent']['f1_macro']:.4f}")
    print(f"Overall Slot Span F1:    {metrics['slot']['span_f1']:.4f}")
    if "intent_en" in metrics:
        print("\nEnglish (en-US):")
        print(f"  Intent Accuracy: {metrics['intent_en']['accuracy']:.4f}")
        print(f"  Slot Span F1:    {metrics['slot_en']['span_f1']:.4f}")
    if "intent_ta" in metrics:
        print("\nTamil (ta-IN):")
        print(f"  Intent Accuracy: {metrics['intent_ta']['accuracy']:.4f}")
        print(f"  Slot Span F1:    {metrics['slot_ta']['span_f1']:.4f}")
    print("========================================")

if __name__ == "__main__":
    main()
