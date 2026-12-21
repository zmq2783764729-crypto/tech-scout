"""公开数据装载和确定性抽样；不调用模型，不根据检索结果筛题。"""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tarfile
import zipfile

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = os.getenv("TECH_SCOUT_PUBLIC_EVAL_RUN", "public-rag-v1")
if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_NAME):
    raise ValueError("评测目录名只能包含字母、数字、下划线和连字符")
DIRECTORY = ROOT / "data/eval" / RUN_NAME
URLS = {
    "scifact.zip": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    "qasper-train-dev-v0.3.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "qasper-test-and-evaluator-v0.3.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
}
CHECKSUMS = {
    "scifact.zip": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "qasper-train-dev-v0.3.tgz": "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
    "qasper-test-and-evaluator-v0.3.tgz": "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72",
}


def stable(key):
    return sha256(("tech-scout-public-v1:" + str(key)).encode()).hexdigest()


def normalized(text):
    return " ".join(text.split())


def scifact():
    with zipfile.ZipFile(DIRECTORY / "downloads/scifact.zip") as archive:
        def lines(name):
            return archive.read("scifact/" + name).decode().splitlines()
        docs = [{"id": str(r["_id"]), "parent": str(r["_id"]), "paper": str(r["_id"]),
                 "text": (r.get("title", "") + "\n" + r["text"]).strip(), "locator": "abstract"}
                for r in map(json.loads, lines("corpus.jsonl"))]
        queries = {str(r["_id"]): r["text"] for r in map(json.loads, lines("queries.jsonl"))}
        cases = []
        for split in ("train", "test"):
            qrels = {}
            for line in lines(f"qrels/{split}.tsv")[1:]:
                query, doc, grade = line.split("\t")
                if int(grade) > 0:
                    qrels.setdefault(query, {})[doc] = int(grade)
            ids = sorted(qrels, key=stable)
            if split == "train":
                ids = ids[:40]
            cases.extend({"id": key, "query": queries[key], "split": split,
                          "gold": qrels[key], "references": [list(qrels[key])], "kind": "claim"} for key in ids)
    assert len(docs) == 5183 and sum(c["split"] == "test" for c in cases) == 300
    assert not ({c["id"] for c in cases if c["split"] == "train"} & {c["id"] for c in cases if c["split"] == "test"})
    return docs, cases


def qasper():
    with tarfile.open(DIRECTORY / "downloads/qasper-test-and-evaluator-v0.3.tgz") as archive:
        papers = json.load(archive.extractfile("qasper-test-v0.3.json"))
    docs, pool, exclusions = {}, [], Counter()
    encoding = tiktoken.get_encoding("cl100k_base")
    for paper_id, paper in sorted(papers.items()):
        paragraphs, lookup = [], {}
        for section_index, section in enumerate(paper["full_text"]):
            for paragraph_index, text in enumerate(section["paragraphs"]):
                if not text.strip():
                    continue
                parent = f"{paper_id}:{section_index}:{paragraph_index}"
                lookup.setdefault(normalized(text), []).append(parent)
                tokens = encoding.encode(text, disallowed_special=())
                for start in range(0, len(tokens), 620):
                    segment = encoding.decode(tokens[start:start + 700])
                    paragraphs.append({"id": f"{parent}:{start}", "parent": parent, "paper": paper_id,
                                       "text": segment, "locator": f"{section['section_name']} / paragraph {paragraph_index + 1}"})
                    if start + 700 >= len(tokens):
                        break
        docs[paper_id] = paragraphs
        for item in paper["qas"]:
            answers = [a["answer"] for a in item["answers"]]
            missing = {a["unanswerable"] for a in answers}
            if len(missing) != 1:
                exclusions["disputed_answerability"] += 1
                continue
            refs, accepted = [], []
            if False in missing:
                for answer in answers:
                    evidence = answer["evidence"]
                    if not evidence or any(normalized(e) not in lookup for e in evidence):
                        continue
                    refs.append(sorted({key for e in evidence for key in lookup[normalized(e)]}))
                    accepted.append(answer)
                if not accepted:
                    exclusions["non_text_or_unmatched_evidence"] += 1
                    continue
                kind = ("yes_no" if all(a["yes_no"] is not None for a in accepted)
                        else "extractive" if any(a["extractive_spans"] for a in accepted) else "abstractive")
            else:
                kind, accepted = "unanswerable", answers
            pool.append({"id": item["question_id"], "paper": paper_id, "title": paper["title"],
                         "query": item["question"].strip(), "kind": kind, "split": "test",
                         "gold": {key: 1 for group in refs for key in group}, "references": refs,
                         "answers": accepted})
    selected, counts = [], Counter()
    for kind, quota in [("unanswerable", 20), ("abstractive", 15), ("yes_no", 15), ("extractive", 50)]:
        eligible = sorted((c for c in pool if c["kind"] == kind), key=lambda c: stable(c["id"]))
        chosen = 0
        for case in eligible:
            if counts[case["paper"]] >= 2:
                continue
            selected.append(case)
            counts[case["paper"]] += 1
            chosen += 1
            if chosen == quota:
                break
        if chosen != quota:
            raise ValueError(f"QASPER {kind}: {chosen}/{quota}")
    for kind in {c["kind"] for c in selected}:
        audit = sorted((c for c in selected if c["kind"] == kind), key=lambda c: stable(c["id"]))[:5]
        for case in audit:
            case["audit"] = True
    chosen_docs = [doc for paper in sorted(counts) for doc in docs[paper]]
    return chosen_docs, selected, {"original_papers": len(papers), "eligible_by_kind": dict(Counter(c["kind"] for c in pool)),
                                  "excluded": dict(exclusions), "selected_papers": len(counts),
                                  "selected_by_kind": dict(Counter(c["kind"] for c in selected))}


def prepare():
    """只读取压缩包中的已知成员，避免解压路径穿越。"""
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    download_directory = DIRECTORY / "downloads"
    download_directory.mkdir(exist_ok=True)
    import httpx
    with httpx.Client(follow_redirects=True, timeout=180) as client:
        for name, url in URLS.items():
            target = download_directory / name
            if not target.exists():
                result = client.get(url)
                result.raise_for_status()
                target.write_bytes(result.content)
            if sha256(target.read_bytes()).hexdigest() != CHECKSUMS[name]:
                raise ValueError("下载文件校验失败：" + name)
    manifest = {name: {"url": url, "bytes": (DIRECTORY / "downloads" / name).stat().st_size,
                       "sha256": sha256((DIRECTORY / "downloads" / name).read_bytes()).hexdigest()}
                for name, url in URLS.items()}
    for name, value in [("scifact", scifact()), ("qasper", qasper())]:
        docs, cases = value[:2]
        directory = DIRECTORY / name
        directory.mkdir(exist_ok=True)
        for filename, rows in [("documents.jsonl", docs), ("cases.jsonl", cases)]:
            content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            target = directory / filename
            if target.exists() and target.read_text(encoding="utf-8") != content:
                raise ValueError("已冻结的数据发生变化：" + str(target))
            target.write_text(content, encoding="utf-8")
        manifest[name] = {"documents": len(docs), "cases": len(cases), "case_sha256": sha256((directory / "cases.jsonl").read_bytes()).hexdigest()}
        if name == "qasper":
            manifest[name].update(value[2])
    (DIRECTORY / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    prepare()
