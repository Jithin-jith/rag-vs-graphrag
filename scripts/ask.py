"""CLI: ask a question against the knowledge graph."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.query import ask


def main():
    parser = argparse.ArgumentParser(description="Ask a question using GraphRAG.")
    parser.add_argument("question", help="The question to ask")
    parser.add_argument("--show-context", action="store_true", help="Print retrieved context")
    args = parser.parse_args()

    result = ask(args.question)

    print(f"\nQuestion: {result['question']}")
    print(f"\nAnswer:\n{result['answer']}")

    if args.show_context:
        print("\n--- Graph Context ---")
        print(result["graph_context"] or "(none)")
        print("\n--- Vector Chunks ---")
        for c in result["vector_chunks"]:
            print(f"[score={c['score']:.3f}] {c['text'][:120]}...")


if __name__ == "__main__":
    main()
