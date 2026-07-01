import argparse
import json
from src.config import CONFIG
from src.inference import JointNLUPipeline

def main():
    parser = argparse.ArgumentParser(description="Interactive Inference")
    parser.add_argument("--text", type=str, help="Text to parse")
    args = parser.parse_args()
    pipeline = JointNLUPipeline(
        CONFIG["output_model_dir"],
        CONFIG["tokenizer_model"],
        CONFIG["intent_label_path"],
        CONFIG["slot_label_path"]
    )
    if args.text:
        res = pipeline.predict(args.text)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print("Interactive Mode. Type 'quit' or 'exit' to stop.")
        while True:
            text = input("\nEnter text > ")
            if text.strip().lower() in ["quit", "exit"]:
                break
            if text.strip():
                try:
                    res = pipeline.predict(text)
                    print(json.dumps(res, indent=2, ensure_ascii=False))
                except Exception as e:
                    print(f"Error: {e}")

if __name__ == "__main__":
    main()
