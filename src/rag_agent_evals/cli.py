"""Command line: rag-evals {ingest, ask, chat, eval}."""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

from rag_agent_evals.config import Settings


def _agent(settings: Settings):
    from rag_agent_evals.graph import build_graph
    from rag_agent_evals.llm import make_llm_fns
    from rag_agent_evals.store import ChromaStore

    grade, answer, rewrite = make_llm_fns(settings)
    return build_graph(
        ChromaStore(settings),
        grade=grade,
        answer=answer,
        rewrite=rewrite,
        top_k=settings.top_k,
        max_rewrites=settings.max_rewrites,
    )


def _print_result(state: dict) -> None:
    print(f"\n{state['answer']}\n")
    for c in state.get("citations", []):
        where = f"{c['title']} > {c['heading']}" if c["heading"] else c["title"]
        print(f"  [{c['n']}] {where}  {c['url']}")
    if state.get("suggestions"):
        print("  Closest pages (unverified):")
        for url in state["suggestions"]:
            print(f"    {url}")
    print()


def cmd_ingest(args: argparse.Namespace) -> None:
    from rag_agent_evals.ingest import ingest

    count = ingest(Settings(), refresh=args.refresh)
    print(f"Indexed {count} chunks.")


def cmd_ask(args: argparse.Namespace) -> None:
    _print_result(_agent(Settings()).invoke({"question": args.question}))


def cmd_chat(_args: argparse.Namespace) -> None:
    agent = _agent(Settings())
    print("Ask about MusicBrainz (Ctrl-D to quit).")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question:
            _print_result(agent.invoke({"question": question}))


def cmd_eval(args: argparse.Namespace) -> None:
    from rag_agent_evals.evals.run import format_table, load_configs, load_questions, run_config

    configs = load_configs()
    names = args.configs or list(configs)
    unknown = set(names) - set(configs)
    if unknown:
        sys.exit(f"Unknown config(s): {', '.join(sorted(unknown))}. Known: {', '.join(configs)}")
    questions = load_questions()[: args.limit] if args.limit else load_questions()

    results = {
        name: run_config(name, configs[name], questions, full=not args.retrieval_only)
        for name in names
    }
    print(format_table(results))


def main(argv: list[str] | None = None) -> None:
    # Put .env values (e.g. ANTHROPIC_API_KEY) in the real environment, where the
    # provider SDKs look for them. Variables already set in the shell win.
    load_dotenv()
    parser = argparse.ArgumentParser(prog="rag-evals", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="download, chunk and index the docs")
    p.add_argument("--refresh", action="store_true", help="re-download cached pages")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive question loop")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="run the eval set and log to MLflow")
    p.add_argument("configs", nargs="*", help="config names from configs.yaml (default: all)")
    p.add_argument("--retrieval-only", action="store_true", help="free: no LLM calls")
    p.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
