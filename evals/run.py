"""在项目根目录运行 python -m evals.run，默认只做离线校验。"""

import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path

from evals.dataset import ROOT, index_corpus, load_dataset


async def evaluate(cases, chunks, mode):
    from agent.rag.embedding.embedder import Embedder
    from agent.rag.storage.vector_store import VectorStore
    from evals.measure import measure

    routes = ["rag", "agents"] if mode == "compare" else [mode]
    store = VectorStore(evaluation=True)
    try:
        embedder = Embedder()
        await index_corpus(store, embedder, chunks)
        directory = ROOT.parent / "data" / "eval" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        directory.mkdir(parents=True)
        result = directory / "results.jsonl"
        print(f"逐题保存到 {result}")
        config = {
            "mode": mode, "collection": store.collection_name,
            "chunking": "recursive",
            "embedding_model": os.environ["EMBEDDING_MODEL"],
            "llm_model": os.getenv("LLM_MODEL") if mode != "retrieve" else None,
            "role_models": {role: os.getenv(f"{role.upper()}_MODEL") or os.getenv("LLM_MODEL")
                            for role in ("planner", "researcher", "reviewer", "writer")},
            "rag_route": "single_researcher_with_tools",
            "cases": [case.id for case in cases],
        }
        (directory / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with result.open("x", encoding="utf-8") as output:
            for case in cases:
                for route in routes:
                    print(f"{case.id} / {route}", flush=True)
                    row = await measure(case, route, embedder, store)
                    status = row.get("error") or row["status"]
                    print(f"  {status}  {row['seconds']}s  LLM tokens={row['llm_tokens']}")
                    print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                    if any(f"HTTP {code}" in status for code in (401, 402, 403)):
                        return result
        return result
    finally:
        store.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "retrieve", "rag", "agents", "compare"], default="check")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--case", nargs="+", help="指定题号，例如 C01 C02，优先于 --split")
    parser.add_argument("--report", type=Path, help="从已有 results.jsonl 重新生成报告，不调用服务")
    args = parser.parse_args()
    if args.report:
        result = args.report
    else:
        cases, chunks = load_dataset()
        if args.case:
            if unknown := set(args.case) - {case.id for case in cases}:
                parser.error("不存在的题号 " + ", ".join(sorted(unknown)))
            cases = [case for case in cases if case.id in args.case]
        elif args.split != "all":
            cases = [case for case in cases if case.split == args.split]
        if not cases:
            parser.error("未找到匹配的问题")
        if args.mode == "check":
            print("题目、分组和原文标注校验通过。未连接 Milvus 或模型。")
            return
        try:
            result = asyncio.run(evaluate(cases, chunks, args.mode))
        except Exception as exc:
            from evals.measure import error_label
            raise SystemExit(f"无法运行评测，{error_label(exc)}。请检查 .env、模型服务和 Milvus。") from None

    from evals.report import write_report
    if not write_report(result):
        raise SystemExit("部分调用未完成，详见报告。")


if __name__ == "__main__":
    main()
