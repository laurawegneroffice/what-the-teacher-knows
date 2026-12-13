"""Open-weights teacher: per-code YES/NO ICD-10 prediction
"""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
SEED = 42  # --n sampling is seeded, so a subset is reproducible (--n 100 == the old 100-admission pilot)

SYSTEM_PROMPT = (
    "You are a highly skilled medical coding assistant specializing in ICD-10 "
    "diagnosis coding from hospital discharge summaries. You are given one discharge "
    "summary and one candidate ICD-10 diagnosis code. Decide whether that single "
    "diagnosis is supported by the documentation in the note. Judge only the code you "
    "are shown; ignore other diagnoses the note may contain."
)


def build_messages(note_text, icd_code, long_title, reasoning=False):
    # Note first (shared prefix across this admission's 50 code questions), code + ask last.
    # Reasoning-before-answer (codeseeker tabular-validator style, Motzfeldt et al. App. C):
    # final decision goes in <answer>...</answer>.
    user = (
        "====== Discharge Summary ======\n"
        f"{note_text}\n\n"
        "====== Candidate ICD-10 Code ======\n"
        f"Code: {icd_code}\n"
        f"Description: {long_title}\n\n"
        "====== Instructions ======\n"
        "Analyze the discharge summary to determine whether the patient record supports "
        "assigning this code. Consider documented diagnoses, problems, assessments, and "
        "history. Judge only the code you are shown; ignore other diagnoses the note may "
        "contain.\n\n"
        "Please reason step by step, and output your final answer as exactly YES or NO "
        "within <answer>...</answer>."
    )
    # Non-reasoning models (Qwen2.5): prime chain-of-thought by ending on <think>. Reasoning
    # models (Qwen3-Thinking): the chat template inserts its own <think> scaffolding, so we
    # must NOT add one here -- we just ask for the <answer> after it reasons.
    if not reasoning:
        user += "\n\n<think>"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


ANSWER_RE = re.compile(r"<answer>\s*(YES|NO)\b", re.IGNORECASE)


def extract_answer_and_score(o, tokenizer, reasoning=False):
    """From one vLLM completion: (is_yes, yes_score, parsed_ok).

    Parses YES/NO out of <answer>...</answer>. parsed_ok=False if the tag is absent
    (model didn't follow format) -> caller treats as NO. yes_score is a monotonic
    yes-probability from the answer token's logprob (NaN if it can't be located).

    For reasoning models (Qwen3-Thinking) the answer comes AFTER the </think> tag, and
    the reasoning section may itself mention "<answer>". So we parse from the text after
    the closing </think> (falling back to the whole text if there's no </think>), and
    always score the LAST <answer> in the output -- the final, post-think decision.
    """
    text = o.text or ""
    search_text = text
    if reasoning and "</think>" in text:
        search_text = text.rsplit("</think>", 1)[-1]
    matches = list(ANSWER_RE.finditer(search_text))
    if not matches:
        return False, float("nan"), False
    is_yes = matches[-1].group(1).upper() == "YES"

    score = float("nan")
    try:
        tids = list(o.token_ids)
        lps = o.logprobs
        if lps is not None and tids:
            # The final answer sits at the very end; detokenize the tail and take the LAST
            # <answer> match (skips any <answer> emitted earlier inside the thinking section).
            start = max(0, len(tids) - 60)
            pieces = [tokenizer.decode([t]) for t in tids[start:]]
            tail = "".join(pieces)
            tmatches = list(ANSWER_RE.finditer(tail))
            if tmatches:
                char_idx = tmatches[-1].start(1)  # first char of the last YES/NO
                cum = 0
                for j, piece in enumerate(pieces):
                    if cum <= char_idx < cum + len(piece):
                        pos = start + j
                        cell = lps[pos]
                        if cell is not None and tids[pos] in cell:
                            p = math.exp(cell[tids[pos]].logprob)
                            score = p if is_yes else 1.0 - p
                        break
                    cum += len(piece)
    except Exception:
        score = float("nan")
    return is_yes, score, True


# ---- metrics --------------------------------------------------------------

def precision_at_k(ranked_idx, true_idx_set, k):
    topk = ranked_idx[:k]
    if k == 0:
        return 0.0
    return sum(1 for i in topk if i in true_idx_set) / k


def compute_metrics(y_true, y_pred, ranked_orders):
    from sklearn.metrics import f1_score

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    true_sets = [set(np.where(row == 1)[0]) for row in y_true]
    p5 = np.mean([precision_at_k(r, ts, 5) for r, ts in zip(ranked_orders, true_sets)])
    p8 = np.mean([precision_at_k(r, ts, 8) for r, ts in zip(ranked_orders, true_sets)])
    return {"micro_f1": micro, "macro_f1": macro, "precision@5": p5, "precision@8": p8}


# ---- vLLM backend ---------------------------------------------------------

def _ver(v):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def check_vllm_transformers_compat():
    """transformers 5.x removed tokenizer.all_special_tokens_extended, which vLLM < 0.21.0
    still calls during tokenizer setup -> cryptic AttributeError deep in vLLM. Fail fast with
    a fix instead. (vLLM >=0.21.0 added transformers-v5 support.)"""
    import transformers
    import vllm
    tv, vv = _ver(transformers.__version__), _ver(vllm.__version__)
    if tv >= (5, 0, 0) and vv < (0, 21, 0):
        sys.exit(
            f"ERROR: incompatible versions for the vLLM backend.\n"
            f"  transformers {transformers.__version__} removed `all_special_tokens_extended`,\n"
            f"  which vLLM {vllm.__version__} (<0.21.0) still calls -> the all_special_tokens_extended crash.\n"
            "Fix one of:\n"
            "  (a) upgrade vLLM to >=0.21.0 (adds transformers-v5 support), keeping transformers 5.x, OR\n"
            "  (b) run THIS script in a dedicated env: `pip install 'transformers==4.57.0' 'vllm==0.11.0'`\n"
            "      (the teacher script is self-contained, so a separate env won't affect the\n"
            "       transformers-5.x scripts).\n"
            "Do NOT use --backend transformers for the full val run: with no prefix caching it\n"
            "re-encodes the ~3k-token note for all 50 codes per admission (601k prefills) and is\n"
            "orders of magnitude too slow."
        )


def run_vllm(model_id, prompts, tp, max_model_len, dtype, tokenizer, max_tokens,
             temperature=0.0, top_p=1.0, seed=None, reasoning=False,
             enforce_eager=False, max_num_seqs=256, max_num_batched_tokens=None):
    check_vllm_transformers_compat()
    from vllm import LLM, SamplingParams

    # Forward the batching knobs (None = leave vLLM's own default). enforce_eager disables
    # CUDA graph capture, which can help large-batch hangs (600k+ prompts).
    llm_kwargs = {}
    if max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = max_num_seqs
    if max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = max_num_batched_tokens

    llm = LLM(
        model=model_id,
        tensor_parallel_size=tp,
        dtype=dtype,
        enable_prefix_caching=True,   # the whole point: reuse the note KV across 50 codes
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
        trust_remote_code=True,
        **llm_kwargs,
    )

    # No guided decoding now: the model must generate free reasoning, then close with
    # <answer>YES</answer> / <answer>NO</answer>. logprobs=1 lets us score the answer token.
    # Reasoning models pass temperature>0 (greedy decoding degenerates in thinking mode);
    # seed keeps that reproducible. logprobs scoring works regardless of sampling.
    sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                        logprobs=1, seed=seed)

    t0 = time.time()
    outputs = llm.generate(prompts, sp)
    elapsed = time.time() - t0

    results = [extract_answer_and_score(out.outputs[0], tokenizer, reasoning) for out in outputs]
    return results, elapsed


# ---- transformers fallback (slower, no prefix cache) ----------------------

def run_transformers(model_id, messages_list, tokenizer, batch_size, dtype, max_tokens,
                     temperature=0.0, top_p=1.0, reasoning=False):
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_list
    ]

    # Fallback path: generate reasoning + answer, parse <answer>. No logprob score here,
    # so P@k will be skipped on this backend (use vLLM for the real run).
    do_sample = temperature > 0
    gen_kwargs = {"max_new_tokens": max_tokens, "do_sample": do_sample,
                  "pad_token_id": tokenizer.pad_token_id}
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p)

    results = []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=8192).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, **gen_kwargs)
        for i in range(len(chunk)):
            new = gen[i][enc["input_ids"].shape[1]:]
            text = tokenizer.decode(new, skip_special_tokens=True)
            search_text = text.rsplit("</think>", 1)[-1] if (reasoning and "</think>" in text) else text
            matches = list(ANSWER_RE.finditer(search_text))
            if matches:
                results.append((matches[-1].group(1).upper() == "YES", float("nan"), True))
            else:
                results.append((False, float("nan"), False))
    elapsed = time.time() - t0
    return results, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--notes-path", default=os.environ.get("MIMIC_NOTE_DIR", ""),
                    help="dir containing discharge.csv.gz on the GPU cluster")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--split", default="val", help="cohort split to run on (val/test/train)")
    ap.add_argument("--n", type=int, default=0,
                    help="admissions to sample from the split (0 = all; seeded so a subset is reproducible)")
    ap.add_argument("--out", default="",
                    help="output parquet (default: results/teacher_predictions_<model>_<split>.parquet)")
    ap.add_argument("--prompt-record", default=str(REPO / "notes" / "open_weights_prompt_v2.md"))
    ap.add_argument("--tp", type=int, default=2, help="tensor parallel size (A100 count)")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="pass enforce_eager=True to vLLM (disables CUDA graph capture; can help "
                         "large-batch hangs on 600k+ prompts)")
    ap.add_argument("--max-num-seqs", type=int, default=256,
                    help="vLLM max concurrent sequences per iteration")
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="vLLM max batched tokens per iteration (None = vLLM default)")
    ap.add_argument("--max-note-tokens", type=int, default=3000)
    ap.add_argument("--truncate-side", choices=["front", "last"], default="front",
                    help="front: keep the first N tokens (default); last: keep the last N tokens")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="generation budget (0 = auto: 1024 if reasoning else 512)")
    ap.add_argument("--reasoning-model", choices=["auto", "on", "off"], default="auto",
                    help="Qwen3-style thinking model; auto = on if 'thinking' in --model")
    ap.add_argument("--temperature", type=float, default=-1.0,
                    help="-1 = auto (0.6 if reasoning else 0.0/greedy)")
    ap.add_argument("--top-p", type=float, default=-1.0, help="-1 = auto (0.95 if reasoning else 1.0)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tf-batch-size", type=int, default=8)
    args = ap.parse_args()

    # Reasoning models (Qwen3-Thinking) wrap output in <think>...</think>; auto-detect by name.
    reasoning = ("thinking" in args.model.lower()) if args.reasoning_model == "auto" \
        else (args.reasoning_model == "on")
    if args.max_tokens == 0:
        args.max_tokens = 1024 if reasoning else 512
    if args.temperature < 0:
        args.temperature = 0.6 if reasoning else 0.0     # greedy degenerates in thinking mode
    if args.top_p < 0:
        args.top_p = 0.95 if reasoning else 1.0
    vllm_seed = SEED if args.temperature > 0 else None     # reproducible sampling

    if not args.notes_path:
        sys.exit("ERROR: set --notes-path (or MIMIC_NOTE_DIR) to the dir with discharge.csv.gz on the GPU cluster")

    if not args.out:
        model_safe = re.sub(r"[^A-Za-z0-9.\-]+", "_", args.model)
        args.out = str(REPO / "results" / f"teacher_predictions_{model_safe}_{args.split}.parquet")

    codes = json.load(open(args.codes))
    n_codes = len(codes)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Write the exact prompt template for the record (with placeholders, no PHI)
    write_prompt_record(args.prompt_record, args.model, codes, args.max_note_tokens,
                        args.max_tokens, reasoning, args.truncate_side)

    cohort = pd.read_parquet(args.cohort)
    frame = cohort[cohort["split"] == args.split]
    if frame.empty:
        sys.exit(f"ERROR: no admissions in split '{args.split}'")
    if args.n and args.n < len(frame):
        sample = frame.sample(args.n, random_state=SEED).reset_index(drop=True)  # seeded subset (--n 100 == pilot)
    else:
        sample = frame.reset_index(drop=True)
    n_adm = len(sample)

    sample_hadm = set(sample["hadm_id"])
    notes = pd.read_csv(Path(args.notes_path) / "discharge.csv.gz",
                        usecols=["hadm_id", "note_seq", "text"], low_memory=False)
    notes = notes[notes["hadm_id"].isin(sample_hadm)].sort_values(["hadm_id", "note_seq"])
    note_text = notes.groupby("hadm_id")["text"].first().to_dict()

    def truncate(text):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        # front keeps the first N tokens (default); last keeps the final N
        ids = ids[-args.max_note_tokens:] if args.truncate_side == "last" else ids[:args.max_note_tokens]
        return tokenizer.decode(ids, skip_special_tokens=True)

    # Build all admission x code messages, note truncated once per admission
    messages_list, index_map = [], []
    for ai, row in enumerate(sample.itertuples()):
        note = truncate(note_text.get(row.hadm_id, ""))
        for ci, c in enumerate(codes):
            messages_list.append(build_messages(note, c["icd_code"], c["long_title"], reasoning))
            index_map.append((ai, ci))

    print(f"Built {len(messages_list)} prompts ({n_adm} admissions x {n_codes} codes)", file=sys.stderr)
    print(f"Loading {args.model} via backend={args.backend} "
          f"(reasoning={reasoning}, temp={args.temperature}, max_tokens={args.max_tokens}) ...",
          file=sys.stderr)

    if args.backend == "vllm":
        prompts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_list
        ]
        flat, elapsed = run_vllm(args.model, prompts, args.tp, args.max_model_len,
                                 args.dtype, tokenizer, args.max_tokens,
                                 temperature=args.temperature, top_p=args.top_p,
                                 seed=vllm_seed, reasoning=reasoning,
                                 enforce_eager=args.enforce_eager,
                                 max_num_seqs=args.max_num_seqs,
                                 max_num_batched_tokens=args.max_num_batched_tokens)
    else:
        flat, elapsed = run_transformers(args.model, messages_list, tokenizer,
                                         args.tf_batch_size, args.dtype, args.max_tokens,
                                         temperature=args.temperature, top_p=args.top_p,
                                         reasoning=reasoning)

    # Reshape flat results -> per-admission decisions, scores, parse-ok
    pred_vec = np.zeros((n_adm, n_codes), dtype=int)
    score_mat = np.full((n_adm, n_codes), np.nan, dtype=float)
    parsed_ok = np.zeros((n_adm, n_codes), dtype=bool)
    for (ai, ci), (is_yes, score, ok) in zip(index_map, flat):
        pred_vec[ai, ci] = 1 if is_yes else 0
        score_mat[ai, ci] = score
        parsed_ok[ai, ci] = ok

    n_total = len(flat)
    n_parse_fail = int((~parsed_ok).sum())
    parse_fail_rate = n_parse_fail / n_total
    extraction_rate = int(np.isfinite(score_mat).sum()) / n_total

    # Rank codes by yes-probability for P@k; missing / parse-fail -> ranked last
    ranked_orders = [list(np.argsort(-np.nan_to_num(score_mat[i], nan=-1.0)))
                     for i in range(n_adm)]

    records = []
    for i, row in enumerate(sample.itertuples()):
        pred_idx = list(np.where(pred_vec[i] == 1)[0])
        records.append({
            "hadm_id": row.hadm_id,
            "subject_id": row.subject_id,
            "pred_codes": [codes[j]["icd_code"] for j in pred_idx],
            "pred_vector": pred_vec[i].tolist(),
            "true_vector": list(map(int, row.label_vector)),
            "yes_scores": [None if not np.isfinite(x) else round(float(x), 4) for x in score_mat[i]],
            "parsed_ok": parsed_ok[i].tolist(),
            "n_parse_fail": int((~parsed_ok[i]).sum()),
            "model": args.model,
        })
    preds = pd.DataFrame(records)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(args.out, index=False)

    # ---- reporting (no patient text; reasoning traces are never stored or printed) ----
    metrics = compute_metrics(
        [r["true_vector"] for r in records],
        [r["pred_vector"] for r in records],
        ranked_orders,
    )
    # P@k needs answer-token logprobs; if too few were recoverable, fall back to (c) skip.
    if extraction_rate < 0.5:
        metrics["precision@5"] = float("nan")
        metrics["precision@8"] = float("nan")

    print("=" * 70)
    print(f"Open-weights teacher (reasoning v2): {n_adm} {args.split} admissions")
    print(f"model={args.model}  backend={args.backend}  tp={args.tp}")
    print("=" * 70)
    print(f"Inference wall time: {elapsed:.1f}s over {n_total} prompts")
    print(f"  avg/admission: {elapsed/n_adm:.2f}s   avg/prompt: {elapsed/n_total:.3f}s")
    print(f"Parse-failure rate (<answer> tag missing -> treated as NO): "
          f"{parse_fail_rate:.2%} ({n_parse_fail}/{n_total})")
    print(f"Score-extraction rate (answer-token logprob found): {extraction_rate:.2%}")

    print("\nFirst 5 predictions vs ground truth (ICD codes):")
    for r in records[:5]:
        true_codes = [codes[j]["icd_code"] for j in np.where(np.array(r["true_vector"]) == 1)[0]]
        print(f"\n  hadm_id {r['hadm_id']}")
        print(f"    predicted ({len(r['pred_codes'])}): {r['pred_codes']}")
        print(f"    truth     ({len(true_codes)}): {true_codes}")

    print("\nMetric summary:")
    for k, v in metrics.items():
        label = f"{v:.4f}" if np.isfinite(v) else "n/a (P@k skipped, extraction_rate < 50%)"
        print(f"  {k:12s}: {label}")

    print(f"\nSaved {len(preds)} predictions to {args.out}", file=sys.stderr)


def write_prompt_record(path, model_id, codes, max_note_tokens, max_tokens, reasoning=False,
                        truncate_side="front"):
    example = build_messages("{DISCHARGE_SUMMARY}", codes[0]["icd_code"], codes[0]["long_title"], reasoning)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("# Open-weights teacher prompt template v2 (reasoning before answer)\n\n")
        f.write(f"- Model: `{model_id}`\n")
        if reasoning:
            f.write("- **Reasoning model (Qwen3-Thinking)**: the chat template inserts its own\n")
            f.write("  `<think>...</think>`; we parse the `<answer>` AFTER `</think>`.\n")
        f.write("- One prompt **per candidate code** (50 prompts per admission)\n")
        f.write("- **Reasoning-before-answer**: the model thinks step by step, then emits the\n")
        f.write("  decision inside `<answer>YES</answer>` / `<answer>NO</answer>`. No guided\n")
        f.write("  decoding (it must generate free reasoning first); parse-failures -> NO.\n")
        decode = "sampled (temp 0.6) decoding" if reasoning else "greedy decoding"
        f.write(f"- {decode}, max_tokens={max_tokens} to fit the reasoning\n")
        side = "last" if truncate_side == "last" else "first"
        f.write(f"- Discharge summary truncated to the {side} {max_note_tokens} tokens\n")
        f.write("- Note placed first so vLLM prefix-caches it across the 50 code questions\n")
        f.write("- Structure follows Motzfeldt et al. (codeseeker) tabular-validator prompt\n")
        f.write("  (Appendix C); thinking-enabled decoding beats structured YES/NO (their Fig 5)\n\n")
        f.write("## system\n```\n" + example[0]["content"] + "\n```\n\n")
        f.write("## user (per code; `{DISCHARGE_SUMMARY}` filled at run time)\n```\n"
                + example[1]["content"] + "\n```\n")


if __name__ == "__main__":
    main()
