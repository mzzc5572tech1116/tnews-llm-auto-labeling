import argparse
import os

from src.labeler import run_labeling

DEFAULT_START = 0
DEFAULT_END = 200
DEFAULT_BATCH_SIZE = 100


def default_input_path() -> str:
    candidates = [
        "data/tnews/dev.json",
        "data/tnews/dev.jsonl",
        "data/tnews/val.json",
        "data/tnews/val.jsonl",
        "data/tnews/train.json",
        "data/tnews/train.jsonl",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return "data/tnews/dev.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TNEWS LLM auto labeling")
    parser.add_argument("--input", default=default_input_path(), help="Input JSON/JSONL path")
    parser.add_argument("--output", default="data/predictions.json", help="Output JSON path")
    parser.add_argument("--api-key", default="", help="OpenAI compatible API key")
    parser.add_argument("--start", type=int, default=DEFAULT_START, help="Start index, 0-based and inclusive")
    parser.add_argument("--end", type=int, default=DEFAULT_END, help="End index, 0-based and exclusive; 0 means all remaining")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Intermediate flush size when range size > 200")
    parser.add_argument(
        "--base-url",
        default=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        help="OpenAI compatible base URL",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("DASHSCOPE_MODEL", "qwen-plus"),
        help="Model name",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = args.api_key or os.getenv("DASHSCOPE_API_KEY", "")
    outputs = run_labeling(
        input_path=args.input,
        output_path=args.output,
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        start=args.start,
        end=args.end,
        batch_size=args.batch_size,
        clear_output=True,
    )

    end_text = "end" if args.end == 0 else args.end
    print(f"Processed range [{args.start}, {end_text})")
    print(f"Saved {len(outputs)} predictions to: {args.output}")


if __name__ == "__main__":
    main()
