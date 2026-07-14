"""CLI entrypoint for the contract-processing pipeline.

Examples
--------
    # Process the default subset (50 contracts) and write outputs/results.{csv,json}
    python main.py

    # Quick smoke test on 3 contracts
    python main.py --limit 3

    # Disable few-shot prompting (ablation)
    python main.py --no-few-shot

    # Bonus: semantic search over previously extracted clauses
    python main.py --search "how can the agreement be terminated?"
"""
from __future__ import annotations

import argparse
import logging

from src.config import OUTPUT_DIR, settings
from src.pipeline import run_pipeline, save_results


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _run_search(query: str, top_k: int) -> None:
    from src.semantic_search import ClauseSearchIndex

    results_file = OUTPUT_DIR / "results.json"
    if not results_file.exists():
        raise SystemExit(
            f"{results_file} not found. Run the pipeline first (python main.py)."
        )
    index = ClauseSearchIndex.from_results_file(results_file, settings.embedding_model)
    hits = index.search(query, top_k=top_k)
    if not hits:
        print("No indexed clauses to search.")
        return
    print(f"\nTop {len(hits)} matches for: {query!r}\n")
    for score, rec in hits:
        print(f"[{score:.3f}] {rec.contract_id} / {rec.clause_type}")
        print(f"    {rec.text[:300]}{'...' if len(rec.text) > 300 else ''}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM contract processing pipeline.")
    parser.add_argument("--subset-size", type=int, default=settings.subset_size,
                        help="Number of contracts to select from the dataset.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Hard cap on contracts to process (quick smoke tests).")
    parser.add_argument("--no-few-shot", action="store_true",
                        help="Disable few-shot examples in extraction prompts.")
    parser.add_argument("--output-name", default="results",
                        help="Base filename for outputs (default: results).")
    parser.add_argument("--search", metavar="QUERY", default=None,
                        help="Bonus: semantic search over extracted clauses.")
    parser.add_argument("--top-k", type=int, default=5, help="Results for --search.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    _configure_logging(args.verbose)

    if args.search:
        _run_search(args.search, args.top_k)
        return

    results = run_pipeline(
        subset_size=args.subset_size,
        use_few_shot=not args.no_few_shot,
        limit=args.limit,
    )
    if not results:
        raise SystemExit("No results produced. Check data and configuration.")

    csv_path, json_path = save_results(results, basename=args.output_name)
    print(f"\nProcessed {len(results)} contracts.")
    print(f"  CSV:  {csv_path}")
    print(f"  JSON: {json_path}")


if __name__ == "__main__":
    main()
