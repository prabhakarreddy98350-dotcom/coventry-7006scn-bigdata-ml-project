

import os
from datasets import load_dataset

def write_partition(ds_split, out_dir, part_size=100_000):
    """
    Writes HF dataset split into multiple parquet part files.
    Smaller part_size is safer on 8GB RAM.
    """
    os.makedirs(out_dir, exist_ok=True)
    n = ds_split.num_rows
    part_id = 0

    for start in range(0, n, part_size):
        end = min(start + part_size, n)
        batch = ds_split.select(range(start, end))
        out_path = os.path.join(out_dir, f"part-{part_id:05d}.parquet")
        batch.to_parquet(out_path)
        print(f"Wrote {out_path} rows={end-start}")
        part_id += 1

    print(f"Done. Total parts: {part_id}")

def main():
    ds = load_dataset("openslr/librispeech_lm")
    out_dir = "data/parquet/librispeech_lm/train"
    write_partition(ds["train"], out_dir, part_size=100_000)

if __name__ == "__main__":
    main()