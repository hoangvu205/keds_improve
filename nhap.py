import pandas as pd
from pathlib import Path

src = Path(r"D:\code\keds\archive\captions.txt")
out = Path(r"D:\code\keds\archive\captions_8k_paths.csv")
img_root = Path(r"D:/code/keds/archive/Images")

df = pd.read_csv(src, sep=",")
df = df.drop_duplicates("image")[["image"]].copy()
df["image"] = df["image"].map(lambda x: (img_root / x).as_posix())
df["caption"] = "none"
df = df[["image", "caption"]]

df.to_csv(out, index=False, encoding="utf-8")

assert len(df) == 8091
assert df["image"].map(lambda p: Path(p).is_file()).all()
print("rows:", len(df))