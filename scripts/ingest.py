"""CLI: ingest documents from a directory or inline text into the knowledge graph."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.indexing import index_directory, index_text


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the GraphRAG knowledge graph.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dir", help="Directory containing .txt files to ingest")
    group.add_argument("--text", help="Inline text string to ingest")
    parser.add_argument("--source", default="cli", help="Source label for inline text")
    args = parser.parse_args()

    if args.dir:
        stats = index_directory(args.dir)
    else:
        stats = index_text(args.text, source=args.source)

    print(f"\nDone. Chunks: {stats['chunks']}  |  Triples: {stats['triples']}")


if __name__ == "__main__":
    main()
