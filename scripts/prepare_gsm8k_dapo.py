"""GSM8K in the DAPO-Math-17k format, for the experiment 05 learning test (L5a). Needs network access for the HF dataset.

Every row is shaped like a DAPO-Math-17k row, so training runs the production DAPO reward path:
data_source "math_dapo" -> verl math_dapo.compute_score (+1 / -1, "Answer:" line). The prompt template
is taken from the DAPO-Math-17k parquet itself (the text around the problem statement of its first
row, checked to be identical on 100 rows), not retyped. GSM8K answers are integers, as DAPO's are.

    python scripts/prepare_gsm8k_dapo.py <dapo-math-17k-dedup.parquet> <out_dir>
writes <out_dir>/gsm8k-dapo-train.parquet and gsm8k-dapo-test.parquet (all 1319 test problems).
"""
import json
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset


def dapo_template(dapo_parquet):
    """Longest common prefix / suffix of 200 DAPO prompts = the template around the problem."""
    import os
    texts = [row[0]["content"] for row in pd.read_parquet(dapo_parquet).head(200)["prompt"]]
    pre = os.path.commonprefix(texts)
    post = os.path.commonprefix([t[::-1] for t in texts])[::-1]
    pre = pre[: pre.rfind("\n\n") + 2]          # stop at the blank line before the problem
    post = post[post.find("\n\n"):]              # start at the blank line after the problem
    assert "Answer" in pre and "Answer" in post, (pre, post)
    for t in texts:
        assert t.startswith(pre) and t.endswith(post)
    return pre, post


def gsm8k_answer(sol):
    ans = sol.split("####")[-1].strip().replace(",", "")
    assert ans.lstrip("-").isdigit(), ans
    return ans


def main():
    dapo_parquet, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    pre, post = dapo_template(dapo_parquet)
    print("DAPO template prefix:", json.dumps(pre))
    print("DAPO template suffix:", json.dumps(post))
    ds = load_dataset("openai/gsm8k", "main")
    for split in ("train", "test"):
        rows = []
        for i, ex in enumerate(ds[split]):
            rows.append({
                "data_source": "math_dapo",
                "prompt": [{"role": "user", "content": pre + ex["question"] + post}],
                "ability": "MATH",
                "reward_model": {"style": "rule", "ground_truth": gsm8k_answer(ex["answer"])},
                "extra_info": {"split": split, "index": i, "raw_problem": ex["question"]},
            })
        df = pd.DataFrame(rows)
        path = out_dir / f"gsm8k-dapo-{split}.parquet"
        df.to_parquet(path)
        print(f"{split}: {len(df)} rows -> {path}")
    print("example prompt:\n" + rows[0]["prompt"][0]["content"])


if __name__ == "__main__":
    main()
