import argparse
import os
import sys

from llamaref.core import exec_and_store


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="llamaref",
        description="Run the llama.cpp reference suites and store every case as a GGUF file.",
    )
    ap.add_argument("source_folder", help="test suites folder, or one TS-... suite")
    ap.add_argument("target_folder", help="destination folder with results")
    ap.add_argument("--llama-cpp", default=os.environ.get("LLAMA_CPP_DIR"),
                    help="path to a llama.cpp checkout (default: $LLAMA_CPP_DIR)")
    ap.add_argument("--cc", default="cc", help="C compiler (default: cc)")
    args = ap.parse_args()
    if not args.llama_cpp:
        sys.exit("pass --llama-cpp or set LLAMA_CPP_DIR")
    count = exec_and_store(args.source_folder, args.target_folder, args.llama_cpp, args.cc)
    if count == 0:
        sys.exit(f"no case found in {args.source_folder}")
    print(f"{count} cases stored in {args.target_folder}")


if __name__ == "__main__":
    main()
