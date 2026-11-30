"""Deduplicate DAPO-Math-17k (run with the training environment: pandas, pyarrow).

The published parquet (BytedTsinghua-SIA/DAPO-Math-17k, data/dapo-math-17k.parquet) has 1,791,700
rows: each of the ~17k problems repeated ~100 times. verl filters overlong prompts row by row, which
takes ~12 min on the full file. Keep the first row of each distinct prompt text; everything else
(data_source=math_dapo, reward_model.ground_truth, extra_info) is unchanged.

    python scripts/prepare_dapo_data.py <in.parquet> <out.parquet>
"""
import json
import sys

import pandas as pd


def main():
    src, dst = sys.argv[1], sys.argv[2]
    df = pd.read_parquet(src)
    key = df["prompt"].map(lambda msgs: json.dumps([dict(m) for m in msgs], sort_keys=True))
    out = df.loc[~key.duplicated()].reset_index(drop=True)
    out.to_parquet(dst)
    print(f"{src}: {len(df)} rows -> {dst}: {len(out)} distinct prompts; "
          f"data_source={sorted(out['data_source'].unique())}")


if __name__ == "__main__":
    main()
