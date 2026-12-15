"""
Ragas context precision / context recall for runs that RAG.py already scored.

No answers are generated. The question, retrieved passages and answer of each
query come from the existing rag_ragas_<method>_k10.csv rows, so the new scores
are about exactly what faithfulness / answer_relevancy were computed on.

  context_precision : LLMContextPrecisionWithoutReference. One judge call per
                      retrieved passage ("was this passage useful for the
                      answer?"), averaged as rank-weighted precision.
  context_recall    : LLMContextRecall. Needs a reference answer, which these
                      datasets don't have, so the REFERENCE IS THE TEXT OF THE
                      QRELS-RELEVANT PASSAGE(S) of the query (corpus.jsonl +
                      --ref-qrels, rel > 0, each truncated to --max-doc-chars,
                      the whole reference to --ref-max-chars). One judge call
                      per query: each reference sentence is checked against
                      the retrieved passages.

Resumable like RAG.py: scores go chunk by chunk to a sidecar CSV
(--ctx-csv, default rag_ctx_<method>_k10.csv next to the eval CSV); queries
already in it are skipped. With --deadline the run stops before a chunk that
would not finish and exits 75. When every selected query is scored:
  * means go to --metadata as context_precision<suffix>, context_recall<suffix>
    (+ _nan counts, ctx_num_queries<suffix>, ctx_recall_num_queries<suffix>);
  * the per-query scores are added to the eval CSV as columns
    context_precision / context_recall (rewritten atomically);
  * the done marker(s) are written.

  --estimate   count judge calls / prompt tokens, no judge needed
  --smoke N    score the first N selected queries into <ctx-csv>.smoke.csv,
               print means and s/query; no metadata, no merge, no markers
"""

import argparse
import ast
import json
import math
import os
import random
import sys
import time

import RAG  # noqa: F401  (applies the vertexai shim ragas needs)
from RAG import (EXIT_INCOMPLETE, Retrieval, build_judge, load_qrels_qids,
                 load_queries, update_json_file)

import pandas as pd

CP_COL = "context_precision"
CR_COL = "context_recall"


# ==========================================
# Inputs
# ==========================================
def load_eval_rows(path):
    """{qid: (question, [contexts], answer)} from RAG.py's Ragas CSV (last row of a qid wins)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = {}
    for qid, q, ctx, ans in zip(df["qid"], df["user_input"], df["retrieved_contexts"], df["response"]):
        if not qid:
            continue
        try:
            contexts = ast.literal_eval(ctx) if ctx else []
        except (ValueError, SyntaxError):
            print(f"Warning: unparsable retrieved_contexts for qid {qid}; skipping it.")
            continue
        rows[qid] = (q, [str(c) for c in contexts], ans)
    print(f"  {len(rows)} scored queries in {path}")
    return rows


def select_qids(args, eval_rows):
    """The same query selection as RAG.py (seeded sample of the judged queries), restricted to the CSV."""
    questions_map = load_queries(args.queries_path)
    candidates = list(questions_map)
    if args.qrels:
        judged = load_qrels_qids(args.qrels)
        candidates = [q for q in candidates if q in judged]
    judged_all = list(candidates)
    covers_all = not (args.limit and 0 < args.limit < len(candidates))
    if not covers_all:
        pool = sorted(candidates)
        random.Random(args.sample_seed).shuffle(pool)
        candidates = pool[:args.limit]
    qids = [q for q in candidates if q in eval_rows]
    print(f"{len(qids)} queries selected ({'all judged' if covers_all else f'seed-{args.sample_seed} sample of {args.limit}'}; "
          f"{len(candidates) - len(qids)} of the selection have no row in the eval CSV, i.e. not in the run / no documents).")
    return qids, judged_all, covers_all


def load_relevant(qrels_path, qids):
    """{qid: [docid, ...]} with relevance > 0. BEIR (qid docid score, header) or TREC (qid 0 docid rel)."""
    want = set(qids)
    rel = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                qid, docid, score = parts[0], parts[2], parts[3]
            elif len(parts) == 3:
                qid, docid, score = parts
            else:
                continue
            if qid not in want:
                continue
            try:
                if float(score) <= 0:
                    continue
            except ValueError:          # header line
                continue
            rel.setdefault(qid, []).append(docid)
    return rel


def load_ref_docs(corpus_file, needed, cache):
    """Texts of the needed docids; cached as jsonl (shared by all configs of a dataset).
    Docids missing from the corpus are cached with text null, so they don't force a rescan."""
    docs = None
    if cache and os.path.exists(cache):
        known = {}
        with open(cache, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                known[d["_id"]] = d["text"]
        if needed.issubset(known):
            docs = {k: known[k] for k in needed if known[k] is not None}
            print(f"Loaded {len(docs)} reference passages from cache {cache}")
        else:
            print(f"Reference cache {cache} does not cover these queries; rescanning.")
    if docs is None:
        print(f"Scanning corpus {corpus_file} for {len(needed)} reference passages...")
        docs = Retrieval._load_corpus(corpus_file, needed)
        if cache:
            os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
            tmp = f"{cache}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                for docid in sorted(needed):
                    f.write(json.dumps({"_id": docid, "text": docs.get(docid)}) + "\n")
            os.replace(tmp, cache)
            print(f"Wrote {len(docs)} reference passages to cache {cache}")
    missing = len(needed) - len(docs)
    if missing:
        print(f"Warning: {missing} qrels-relevant passages are not in the corpus.")
    return docs


def build_references(qids, relevant, docs, max_doc_chars, ref_max_chars):
    """{qid: (reference text, [docids used])}; queries with no relevant passage text are left out."""
    refs = {}
    for q in qids:
        ids = [d for d in relevant.get(q, []) if d in docs]
        if not ids:
            continue
        parts = [docs[d][:max_doc_chars] if max_doc_chars else docs[d] for d in ids]
        text = "\n\n".join(parts)
        if ref_max_chars:
            text = text[:ref_max_chars]
        refs[q] = (text, ids)
    return refs


# ==========================================
# Cost estimate
# ==========================================
def estimate(qids, eval_rows, refs, precision_k=0, chars_per_token=4.0):
    """Judge calls and prompt tokens (the real ragas prompt strings, ~4 chars/token)."""
    from ragas.metrics._context_precision import QAC, ContextPrecisionPrompt
    from ragas.metrics._context_recall import QCA, ContextRecallClassificationPrompt
    cp_prompt, cr_prompt = ContextPrecisionPrompt(), ContextRecallClassificationPrompt()

    cp_calls = cp_chars = cr_calls = cr_chars = ref_sentences = 0
    max_cp = max_cr = 0
    for q in qids:
        question, contexts, answer = eval_rows[q]
        for c in (contexts[:precision_k] if precision_k else contexts):
            n = len(cp_prompt.to_string(QAC(question=question, context=c, answer=answer)))
            cp_calls += 1; cp_chars += n; max_cp = max(max_cp, n)
        if q in refs:
            ref = refs[q][0]
            n = len(cr_prompt.to_string(QCA(question=question, context="\n".join(contexts), answer=ref)))
            cr_calls += 1; cr_chars += n; max_cr = max(max_cr, n)
            ref_sentences += max(1, ref.count(". ") + 1)
    tok = lambda c: c / chars_per_token
    # Output: ~70 tokens per precision verdict (reason + 0/1), ~45 per reference sentence for recall.
    cp_out, cr_out = 70 * cp_calls, 45 * ref_sentences
    est = {
        "queries": len(qids), "with_reference": cr_calls,
        "cp_calls": cp_calls, "cr_calls": cr_calls,
        "prompt_tokens": tok(cp_chars + cr_chars), "output_tokens": cp_out + cr_out,
        "cp_prompt_avg": tok(cp_chars / max(1, cp_calls)), "cp_prompt_max": tok(max_cp),
        "cr_prompt_avg": tok(cr_chars / max(1, cr_calls)), "cr_prompt_max": tok(max_cr),
        "ref_sentences_avg": ref_sentences / max(1, cr_calls),
    }
    print(f"\nEstimate for {est['queries']} queries ({est['with_reference']} with a qrels reference):")
    print(f"  context_precision: {cp_calls} judge calls ({cp_calls / max(1, len(qids)):.1f}/query), "
          f"prompt ~{est['cp_prompt_avg']:.0f} tok avg / {est['cp_prompt_max']:.0f} max")
    print(f"  context_recall:    {cr_calls} judge calls, prompt ~{est['cr_prompt_avg']:.0f} tok avg / "
          f"{est['cr_prompt_max']:.0f} max, ~{est['ref_sentences_avg']:.1f} reference sentences/query")
    print(f"  total: {cp_calls + cr_calls} calls, ~{est['prompt_tokens'] / 1e6:.2f}M prompt tokens, "
          f"~{est['output_tokens'] / 1e6:.2f}M output tokens")
    print(f"ESTIMATE_JSON {json.dumps(est)}")
    return est


# ==========================================
# Scoring
# ==========================================
def scored_qids(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    try:
        df = pd.read_csv(path, usecols=["qid"], dtype={"qid": str})
    except (ValueError, pd.errors.EmptyDataError):
        return set()
    return set(df["qid"].dropna())


def score(qids, eval_rows, refs, args, out_csv, deadline, margin):
    """Scores `qids` chunk by chunk into out_csv. Returns True when all of them are in it."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics._context_precision import LLMContextPrecisionWithoutReference
    from ragas.metrics._context_recall import LLMContextRecall
    from ragas.run_config import RunConfig

    done = scored_qids(out_csv)
    todo = [q for q in qids if q not in done]
    print(f"\n{len(done)} queries already scored in {out_csv}; {len(todo)} to go.")
    if not todo:
        return True

    judge_llm, judge_embeddings, _ = build_judge(args)
    cp = LLMContextPrecisionWithoutReference(llm=judge_llm)
    cr = LLMContextRecall(llm=judge_llm)
    run_config = RunConfig(timeout=args.timeout, max_workers=args.max_workers)

    chunk_times = []
    n_chunks = (len(todo) + args.eval_chunk - 1) // args.eval_chunk
    for c in range(n_chunks):
        if deadline:
            est = max(chunk_times) if chunk_times else 0
            if time.time() + est > deadline - margin:
                print(f"Stopping before chunk {c + 1}/{n_chunks}: "
                      f"{(deadline - time.time()) / 60:.0f} min left, last chunk took {est / 60:.0f} min.")
                return False
        chunk = [q for q in todo[c * args.eval_chunk:(c + 1) * args.eval_chunk] if eval_rows[q][1]]
        if not chunk:
            continue
        with_ref = [q for q in chunk if q in refs]
        t0 = time.time()
        print(f"Scoring chunk {c + 1}/{n_chunks} ({len(chunk)} queries, {len(with_ref)} with a reference)...", flush=True)

        # One evaluate() per metric: recall only for queries that have a reference.
        # Precision (one judge call per passage) sees only the top --precision-k passages;
        # recall is one call per query and sees all of them.
        k = args.precision_k or None
        ds_cp = Dataset.from_dict({
            "user_input": [eval_rows[q][0] for q in chunk],
            "retrieved_contexts": [eval_rows[q][1][:k] for q in chunk],
            "response": [eval_rows[q][2] for q in chunk],
        })
        res_cp = evaluate(dataset=ds_cp, metrics=[cp], llm=judge_llm, embeddings=judge_embeddings,
                          run_config=run_config).to_pandas()
        cp_scores = dict(zip(chunk, res_cp[cp.name]))

        cr_scores = {}
        if with_ref:
            ds_cr = Dataset.from_dict({
                "user_input": [eval_rows[q][0] for q in with_ref],
                "retrieved_contexts": [eval_rows[q][1] for q in with_ref],
                "reference": [refs[q][0] for q in with_ref],
            })
            res_cr = evaluate(dataset=ds_cr, metrics=[cr], llm=judge_llm, embeddings=judge_embeddings,
                              run_config=run_config).to_pandas()
            cr_scores = dict(zip(with_ref, res_cr[cr.name]))

        df = pd.DataFrame({
            "qid": chunk,
            CP_COL: [cp_scores.get(q, math.nan) for q in chunk],
            CR_COL: [cr_scores.get(q, math.nan) for q in chunk],
            "n_contexts": [len(eval_rows[q][1]) for q in chunk],
            "n_precision_contexts": [len(eval_rows[q][1][:k]) for q in chunk],
            "reference_docids": [";".join(refs[q][1]) if q in refs else "" for q in chunk],
        })
        write_header = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
        df.to_csv(out_csv, mode="a", header=write_header, index=False)
        chunk_times.append(time.time() - t0)
        print(f"  chunk {c + 1} done in {chunk_times[-1]:.0f}s ({chunk_times[-1] / len(chunk):.1f}s/query)", flush=True)

    # Queries with no retrieved passages never get a row (same as RAG.py); don't wait for them.
    want = {q for q in qids if eval_rows[q][1]}
    return want.issubset(scored_qids(out_csv))


def summarise(ctx_csv, qids, suffix):
    df = pd.read_csv(ctx_csv, dtype={"qid": str}).drop_duplicates("qid", keep="last")
    df = df[df["qid"].isin(set(qids))]
    out = {}
    for col in (CP_COL, CR_COL):
        s = pd.to_numeric(df[col], errors="coerce")
        out[f"{col}{suffix}"] = float(s.mean()) if s.notna().any() else 0.0
        out[f"{col}_nan{suffix}"] = int(s.isna().sum())
    has_ref = df["reference_docids"].fillna("").astype(str).str.len() > 0
    out[f"ctx_num_queries{suffix}"] = int(len(df))
    out[f"ctx_recall_num_queries{suffix}"] = int(has_ref.sum())
    return out


def merge_into_eval_csv(eval_csv, ctx_csv, attempts=3):
    """Add/overwrite columns context_precision / context_recall of the eval CSV (atomic rewrite)."""
    ctx = pd.read_csv(ctx_csv, dtype=str, keep_default_na=False).drop_duplicates("qid", keep="last")
    cp_map, cr_map = dict(zip(ctx["qid"], ctx[CP_COL])), dict(zip(ctx["qid"], ctx[CR_COL]))
    for _ in range(attempts):
        before = os.stat(eval_csv)
        df = pd.read_csv(eval_csv, dtype=str, keep_default_na=False)
        df[CP_COL] = df["qid"].map(cp_map).fillna("")
        df[CR_COL] = df["qid"].map(cr_map).fillna("")
        tmp = f"{eval_csv}.tmp{os.getpid()}"
        df.to_csv(tmp, index=False)
        after = os.stat(eval_csv)
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            os.replace(tmp, eval_csv)
            print(f"Added columns {CP_COL}, {CR_COL} to {eval_csv} ({len(df)} rows)")
            return True
        os.remove(tmp)
        print(f"{eval_csv} changed while merging (another job appending?); retrying.")
        time.sleep(5)
    print(f"WARNING: could not merge into {eval_csv}; rerun with --merge-only later.")
    return False


# ==========================================
# Main
# ==========================================
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--eval-csv", required=True, help="RAG.py's rag_ragas_<method>_k10.csv.")
    p.add_argument("--ctx-csv", default=None,
                   help="Sidecar with the per-query scores (default: rag_ctx_<method>_k10.csv next to --eval-csv).")
    p.add_argument("--corpus-file", required=True, help="corpus.jsonl (for the reference passages).")
    p.add_argument("--queries-path", required=True, help="Queries file (for the query selection, as RAG.py).")
    p.add_argument("--qrels", required=True, help="qrels RAG.py selected the judged queries from.")
    p.add_argument("--ref-qrels", default=None, help="qrels for the reference passages (default --qrels).")
    p.add_argument("--ref-cache", default=None, help="jsonl cache of the reference passages (shared per dataset).")
    p.add_argument("--max-doc-chars", type=int, default=2000, help="Truncate each reference passage (as RAG.py's contexts).")
    p.add_argument("--ref-max-chars", type=int, default=2000, help="Truncate the whole reference (keeps the judge prompt in context).")
    p.add_argument("--metadata", default=None, help="metadata.json to update.")
    p.add_argument("--metadata-suffix", default="", help="e.g. _q1000 for the sample.")
    p.add_argument("--done-marker", default=None, help="Default <eval-csv>.ctx_done<suffix or _all>.")
    p.add_argument("--all-done-marker", default=None, help="Also written when the selection is every judged query.")
    p.add_argument("--limit", type=int, default=0, help="Same as RAG.py --limit (seeded sample; 0 = all).")
    p.add_argument("--sample-seed", type=int, default=0)
    # judge: identical to RAG.py
    p.add_argument("--judge-backend", choices=["ollama", "openai"], default="ollama")
    p.add_argument("--judge-base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--judge-num-ctx", type=int, default=8192)
    p.add_argument("--judge-max-tokens", type=int, default=1024)
    p.add_argument("--judge-stop-token-ids", default="")   # Llama-3 vLLM judge: 128001,128009
    p.add_argument("--ollama-port", type=int, default=11434)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--max-workers", type=int, default=32)
    p.add_argument("--eval-chunk", type=int, default=200)
    p.add_argument("--precision-k", type=int, default=int(os.environ.get("CTX_PRECISION_K", 5)),
                   help="context_precision judges only the top K retrieved passages (0 = all). "
                        "Rank-weighted, so the top ones dominate anyway; halves the judge calls at k=10.")
    p.add_argument("--deadline", type=float, default=0)
    p.add_argument("--deadline-margin", type=float, default=900)
    p.add_argument("--restart", action="store_true", help="Discard the sidecar and markers first.")
    p.add_argument("--estimate", action="store_true", help="Only count judge calls / tokens.")
    p.add_argument("--smoke", type=int, default=0, help="Score only the first N queries into <ctx-csv>.smoke.csv.")
    p.add_argument("--no-merge", action="store_true", help="Don't add the columns to the eval CSV.")
    p.add_argument("--merge-only", action="store_true", help="Only merge an existing sidecar into the eval CSV.")
    args = p.parse_args()

    started = time.time()
    if args.ctx_csv is None:
        d, b = os.path.split(args.eval_csv)
        args.ctx_csv = os.path.join(d, b.replace("rag_ragas_", "rag_ctx_", 1) if "rag_ragas_" in b
                                    else b[:-4] + "_ctx.csv")
    suffix_tag = args.metadata_suffix or "_all"
    done_marker = args.done_marker or f"{args.eval_csv}.ctx_done{suffix_tag}"

    if args.merge_only:
        sys.exit(0 if merge_into_eval_csv(args.eval_csv, args.ctx_csv) else 1)

    if args.restart:
        for path in [args.ctx_csv, done_marker] + ([args.all_done_marker] if args.all_done_marker else []):
            if os.path.exists(path):
                print(f"Removing {path}")
                os.remove(path)

    print(f"Loading {args.eval_csv}...")
    eval_rows = load_eval_rows(args.eval_csv)
    qids, judged_all, covers_all = select_qids(args, eval_rows)
    if not qids:
        print("ERROR: no queries selected; is the eval CSV empty or from another dataset?")
        sys.exit(1)

    # Reference passages for every judged query, so one cache serves the sample and the full run.
    ref_qrels = args.ref_qrels or args.qrels
    relevant = load_relevant(ref_qrels, judged_all)
    needed = {d for q in judged_all for d in relevant.get(q, [])}
    docs = load_ref_docs(args.corpus_file, needed, args.ref_cache)
    refs = build_references(qids, relevant, docs, args.max_doc_chars, args.ref_max_chars)
    print(f"{len(refs)} of {len(qids)} selected queries have a reference "
          f"(qrels-relevant passage text from {ref_qrels}).  Data loaded at {time.time() - started:.0f}s")

    if args.estimate:
        estimate(qids, eval_rows, refs, args.precision_k)
        return

    if args.smoke:
        smoke_csv = f"{args.ctx_csv}.smoke.csv"
        if os.path.exists(smoke_csv):
            os.remove(smoke_csv)
        sel = qids[:args.smoke]
        estimate(sel, eval_rows, refs, args.precision_k)
        t0 = time.time()
        score(sel, eval_rows, refs, args, smoke_csv, 0, 0)
        took = time.time() - t0
        s = summarise(smoke_csv, sel, "")
        print(f"\nSMOKE {len(sel)} queries in {took:.0f}s ({took / max(1, len(sel)):.1f}s/query): {s}")
        print(f"SMOKE -> {len(qids)} queries of this config would take ~{took / max(1, len(sel)) * len(qids) / 60:.0f} min "
              f"(small samples underuse the {args.max_workers} workers, so this is an upper bound).")
        print(f"Per-query scores: {smoke_csv}")
        return

    complete = score(qids, eval_rows, refs, args, args.ctx_csv, args.deadline, args.deadline_margin)
    print(f"Scoring stopped at {time.time() - started:.0f}s (complete={complete})")
    if not complete:
        print("Out of time; resubmit to continue.")
        sys.exit(EXIT_INCOMPLETE)

    final = summarise(args.ctx_csv, qids, args.metadata_suffix)
    if covers_all and args.metadata_suffix:
        final.update(summarise(args.ctx_csv, qids, ""))   # the sample was every judged query
    final["rag_ctx_judge"] = os.environ.get("JUDGE_LABEL", args.judge_model or os.environ.get("JUDGE_MODEL", "qwen3:8b"))
    final["rag_ctx_reference"] = (f"context_recall reference = qrels-relevant passage text "
                                  f"({os.path.basename(ref_qrels)}, rel>0, {args.max_doc_chars} chars/passage, "
                                  f"{args.ref_max_chars} chars total); context_precision = "
                                  f"LLMContextPrecisionWithoutReference (no reference) over the top "
                                  f"{args.precision_k or 'all'} passages")
    final["context_precision_k"] = args.precision_k or "all"
    if args.metadata:
        print(f"\nUpdating {args.metadata} with {final}")
        update_json_file(args.metadata, final)
    if not args.no_merge:
        merge_into_eval_csv(args.eval_csv, args.ctx_csv)
    n = final[f"ctx_num_queries{args.metadata_suffix}"]
    for marker in [done_marker] + ([args.all_done_marker] if covers_all and args.all_done_marker else []):
        with open(marker, "w") as f:
            f.write(f"{n}\n")
    print(f"Total time: {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
