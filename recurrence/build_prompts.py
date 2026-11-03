"""Build the factual-completion prompt set.

Sources, in order: ROME's known_1000 (well-known facts across ~34 relations),
then CounterFact. Each item's text is an instruction line, three solved
examples of the same relation from the same source (held out of the test
set), then the test prompt, so the answer is the natural next token rather
than " the". Keeps items whose true answer is a single Qwen3-4B token and that
the model gets right top-1, capped per relation for variety. A sample of the
items the model gets wrong is saved separately.

Correctness is read from the native logits: jlens's ``forward`` returns the
decoder output after the final norm, so ``unembed`` on it would norm twice.
"""
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import torch
from datasets import load_dataset

from common import RESULTS, load

N_TARGET = 1000
PER_RELATION_CAP = 60
MAX_COUNTERFACT_TRIED = 8000
N_DEMOS = 3
SEED = 0
INSTRUCTION = "Complete each sentence with the correct fact.\n"
KNOWN_URL = "https://rome.baulab.info/data/dsets/known_1000.json"
KNOWN_PATH = Path("/workspace/known_1000.json")


def load_sources():
    if not KNOWN_PATH.exists():
        urllib.request.urlretrieve(KNOWN_URL, KNOWN_PATH)
    known = [
        {"source": "known_1000", "prompt": r["prompt"], "answer": " " + r["attribute"].strip(),
         "relation_id": r["relation_id"], "subject": r["subject"]}
        for r in json.loads(KNOWN_PATH.read_text())
    ]
    counterfact = [
        {"source": "counterfact", "prompt": r["prompt"], "answer": r["target_true"],
         "relation_id": r["relation_id"], "subject": r["subject"]}
        for r in load_dataset("NeelNanda/counterfact-tracing", split="train")
    ]
    rng = random.Random(SEED)
    rng.shuffle(known)
    rng.shuffle(counterfact)
    return known, counterfact


def main():
    hf_model, model, _ = load(lens_file=None)
    tok = model.tokenizer
    single = lambda answer: len(tok.encode(answer, add_special_tokens=False)) == 1
    known, counterfact = load_sources()

    kept, wrong, per_rel, seen = [], [], Counter(), set()
    for rows, max_tried in ((known, None), (counterfact, MAX_COUNTERFACT_TRIED)):
        by_rel = defaultdict(list)
        for r in rows:
            if single(r["answer"]):
                by_rel[r["relation_id"]].append(r)
        demos = {rel: items[:N_DEMOS] for rel, items in by_rel.items() if len(items) > N_DEMOS}
        seen |= {d["prompt"] for ds in demos.values() for d in ds}
        tried = 0
        for row in rows:
            if len(kept) >= N_TARGET or (max_tried and tried >= max_tried):
                break
            prompt, rel = row["prompt"], row["relation_id"]
            if rel not in demos or prompt in seen or per_rel[rel] >= PER_RELATION_CAP:
                continue
            seen.add(prompt)
            answer_ids = tok.encode(row["answer"], add_special_tokens=False)
            if len(answer_ids) != 1 or len(tok.decode(answer_ids[0]).strip()) < 2:
                continue
            tried += 1
            text = INSTRUCTION + "".join(f"{d['prompt']}{d['answer']}.\n" for d in demos[rel]) + prompt
            ids = model.encode(text)
            with torch.no_grad():
                logits = hf_model(input_ids=ids).logits[0, -1]
            top1 = int(logits.argmax())
            item = dict(row, text=text, answer_id=answer_ids[0], model_top1=tok.decode(top1), seq_len=int(ids.shape[1]))
            if top1 == answer_ids[0]:
                kept.append(item)
                per_rel[rel] += 1
            else:
                wrong.append(item)
        src_kept = sum(1 for k in kept if k["source"] == row["source"])
        print(f"{row['source']}: tried {tried}, kept {src_kept}")

    n_tried = len(kept) + len(wrong)
    print(f"kept {len(kept)} correct of {n_tried} single-token items "
          f"({len(kept) / n_tried:.0%} accuracy), {len(per_rel)} relations")
    print("relations:", per_rel.most_common())
    lens = [x["seq_len"] for x in kept]
    print(f"seq_len min={min(lens)} median={sorted(lens)[len(lens) // 2]} max={max(lens)}")
    print("example:\n" + kept[0]["text"] + " ->" + kept[0]["answer"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "prompts.json").write_text(json.dumps(kept, indent=1))
    (RESULTS / "prompts_wrong.json").write_text(json.dumps(wrong[:2000], indent=1))


if __name__ == "__main__":
    main()
