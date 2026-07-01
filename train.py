import argparse
import json
from src.config import CONFIG
from src.data_loading import load_massive_bilingual, extract_corpus
from src.slot_parser import build_slot_label_map
from src.tokenizer_builder import train_tokenizer, build_intent_label_map, BilingualTokenizer
from src.data_preprocessing import preprocess_dataset
from src.dataset import get_dataloaders
from src.model.joint_nlu import JointNLU
from src.trainer import Trainer
from src.evaluator import get_evaluator

def parse_args():
    parser = argparse.ArgumentParser(description="Train Joint NLU Model")
    parser.add_argument("--stage", type=str, default="all", choices=["data", "tokenizer", "preprocess", "train", "all"])
    return parser.parse_args()

def main():
    args = parse_args()
    if args.stage in ["data", "all"]:
        print("Stage 1: Downloading & formatting data...")
        dataset = load_massive_bilingual(CONFIG["data_raw_dir"])
        extract_corpus(dataset, CONFIG["corpus_path"])
    if args.stage in ["tokenizer", "all"]:
        print("Stage 2: Building labels & tokenizer...")
        if "dataset" not in locals():
            dataset = load_massive_bilingual(CONFIG["data_raw_dir"])
        build_intent_label_map(dataset, CONFIG["intent_label_path"])
        build_slot_label_map(dataset, CONFIG["slot_label_path"])
        train_tokenizer(CONFIG["corpus_path"], CONFIG["tokenizer_model"].replace(".model", ""), CONFIG["vocab_size"])
    if args.stage in ["preprocess", "all"]:
        print("Stage 3: Tokenizing & BIO Alignment...")
        if "dataset" not in locals():
            dataset = load_massive_bilingual(CONFIG["data_raw_dir"])
        tokenizer = BilingualTokenizer(CONFIG["tokenizer_model"])
        with open(CONFIG["slot_label_path"]) as f:
            slot_label_map = json.load(f)
        preprocess_dataset(dataset, tokenizer, slot_label_map, CONFIG["max_seq_len"], CONFIG["data_processed_dir"])
    if args.stage in ["train", "all"]:
        print("Stage 4: Training...")
        train_dl, val_dl, test_dl = get_dataloaders(
            CONFIG["data_processed_dir"], 
            CONFIG["train_batch_size"], 
            CONFIG["eval_batch_size"],
            CONFIG["token_dropout_prob"],
            CONFIG["token_shuffle_prob"],
            CONFIG["num_workers"]
        )
        with open(CONFIG["slot_label_path"]) as f:
            id2slot = {str(v): k for k, v in json.load(f).items()}
        eval_fn = get_evaluator(id2slot)
        model = JointNLU(CONFIG)
        model.init_crf_transitions(id2slot)
        trainer = Trainer(model, train_dl, val_dl, CONFIG, eval_fn)
        trainer.train()

if __name__ == "__main__":
    main()
