import json
from pathlib import Path
import requests
import pymupdf4llm
from huggingface_hub import hf_hub_download

# --- Configuration ---
DOCS_PER_TYPE = 5  # 5 positive docs + 5 distractor docs (10 total)
REPO_ID = "vectara/open_ragbench"
PREFIX = "pdf/arxiv"

PDF_DIR = Path("raw_pdfs")
MD_DIR = Path("corpus/docs")
EVAL_PATH = Path("eval.json")


def load_hf_json(filename: str) -> dict:
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"{PREFIX}/{filename}",
        repo_type="dataset",
    )
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_doc_ids(pdf_urls: dict, queries: dict, qrels: dict, answers: dict, count: int) -> tuple[list[str], list[str]]:
    positive_ids = []
    for qid, qinfo in queries.items():
        if qinfo.get("source") == "text" and qid in qrels and qid in answers:
            doc_id = qrels[qid]["doc_id"]
            if doc_id in pdf_urls and doc_id not in positive_ids:
                positive_ids.append(doc_id)
            if len(positive_ids) == count:
                break

    all_relevant_ids = {v["doc_id"] for v in qrels.values()}
    distractor_ids = [
        doc_id for doc_id in pdf_urls
        if doc_id not in all_relevant_ids
    ][:count]

    return positive_ids, distractor_ids


def download_and_convert(doc_ids: list[str], pdf_urls: dict) -> set[str]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    MD_DIR.mkdir(parents=True, exist_ok=True)

    downloaded = set()
    for doc_id in doc_ids:
        pdf_path = PDF_DIR / f"{doc_id}.pdf"
        md_path = MD_DIR / f"{doc_id}.md"

        try:
            if not pdf_path.exists():
                print(f"Downloading {doc_id}...")
                resp = requests.get(pdf_urls[doc_id], timeout=30)
                resp.raise_for_status()
                pdf_path.write_bytes(resp.content)

            if not md_path.exists():
                print(f"Converting {doc_id}.pdf -> Markdown...")
                md_text = pymupdf4llm.to_markdown(str(pdf_path))
                md_path.write_text(md_text, encoding="utf-8")

            downloaded.add(doc_id)
        except Exception as e:
            print(f"Skipping {doc_id} due to error: {e}")

    return downloaded


def build_eval_set(downloaded_ids: set[str], queries: dict, qrels: dict, answers: dict) -> list[dict]:
    eval_set = []
    for qid, qinfo in queries.items():
        if qinfo.get("source") != "text" or qid not in qrels or qid not in answers:
            continue
        doc_id = qrels[qid]["doc_id"]
        if doc_id in downloaded_ids:
            eval_set.append({
                "id": qid,
                "question": qinfo["query"],
                "expected_source": f"{doc_id}.md",
                "expected_section_id": qrels[qid].get("section_id"),
                "expected_answer": answers[qid],
                "type": qinfo.get("type"),
            })
    return eval_set


def main():
    pdf_urls = load_hf_json("pdf_urls.json")
    queries = load_hf_json("queries.json")
    qrels = load_hf_json("qrels.json")
    answers = load_hf_json("answers.json")

    positive_ids, distractor_ids = select_doc_ids(
        pdf_urls, queries, qrels, answers, count=DOCS_PER_TYPE
    )
    print(f"Selected {len(positive_ids)} positive + {len(distractor_ids)} distractor docs")

    downloaded = download_and_convert(positive_ids + distractor_ids, pdf_urls)
    eval_set = build_eval_set(downloaded, queries, qrels, answers)

    EVAL_PATH.write_text(json.dumps(eval_set, indent=2), encoding="utf-8")
    print(f"\nDone! Converted {len(downloaded)} PDFs to {MD_DIR}/")
    print(f"Saved {len(eval_set)} eval questions to {EVAL_PATH}")


if __name__ == "__main__":
    main()