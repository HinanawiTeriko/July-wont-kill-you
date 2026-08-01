import argparse


def load_model(model_path, checkpoint_path=None):
    from qwen_asr import Qwen3ASRModel
    from peft import PeftModel
    base = Qwen3ASRModel.from_pretrained(model_path)
    if checkpoint_path:
        base.model = PeftModel.from_pretrained(base.model, checkpoint_path)
    return base


def main():
    parser = argparse.ArgumentParser("Qwen3-ASR inference")
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--audio", required=True)
    args = parser.parse_args()
    base = load_model(args.model, args.checkpoint)
    results = base.transcribe(audio=args.audio)
    print(results[0].text if results else "")


if __name__ == "__main__":
    main()
