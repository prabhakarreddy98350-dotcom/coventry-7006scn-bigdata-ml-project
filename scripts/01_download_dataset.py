

import os
from datasets import load_dataset

def main():
    os.makedirs("data/raw", exist_ok=True)

    ds = load_dataset("openslr/librispeech_lm")
    print("Loaded splits:", list(ds.keys()))

    for split in ds.keys():
        print(f"{split}: num_rows={ds[split].num_rows}, cols={ds[split].column_names}")
        print("Example:", ds[split][0])

   
    sample = ds["train"].select(range(min(1000, ds["train"].num_rows)))
    sample_path = "data/raw/librispeech_lm_train_sample.parquet"
    sample.to_parquet(sample_path)
    print("Saved sample parquet:", sample_path)

if __name__ == "__main__":
    main()