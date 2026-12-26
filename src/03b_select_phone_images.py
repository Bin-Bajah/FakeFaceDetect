import shutil
from pathlib import Path
import pandas as pd

SEED = 2026
send = Path("data/phone/send")
out_csv = Path("outputs/phone/phone_selection.csv")
if send.exists() or out_csv.exists():
    raise SystemExit("STOP: data/phone/send or phone_selection.csv already exists. Nothing changed.")

pool = pd.read_csv("outputs/pool/pool.csv", low_memory=False)
man = pd.read_csv("outputs/manifest.csv", usecols=["image_id", "skin_group"])
df = pool.merge(man, on="image_id", how="left", validate="one_to_one")
df["family"] = df["family"].fillna("real")
assert df["skin_group"].notna().all(), "missing skin_group"
assert df["group_id"].notna().all(), "missing group_id"
test = df[df["split"] == "test"].sort_values("image_id")
print("Test families:", test["family"].value_counts().to_dict())

picks = []
for g in ["light", "medium", "dark"]:
    r = test[(test["family"] == "real") & (test["skin_group"] == g)].sample(frac=1, random_state=SEED)
    first = r.drop_duplicates("group_id")
    rest = r.drop(first.index)
    p = pd.concat([first, rest]).head(100)
    assert len(p) == 100, f"only {len(p)} real images for {g}"
    picks.append(p)

for f in ["gan", "diffusion", "faceswap", "reenact"]:
    x = test[(test["family"] == f) & (test["skin_group"] != "unknown")]
    assert len(x) >= 75, f"only {len(x)} fake images for {f}"
    picks.append(x.sample(75, random_state=SEED))

sel = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)
sel["phone_file"] = [f"p{i:03d}.png" for i in range(1, len(sel) + 1)]
sel["real_or_fake"] = ["real" if f == "real" else "fake" for f in sel["family"]]
sel["seed"] = SEED

assert len(sel) == 600
assert sel["image_id"].is_unique
assert (sel["split"] == "test").all()
missing = [p for p in sel["path"] if not Path(p).is_file()]
assert not missing, f"{len(missing)} files missing, e.g. {missing[:3]}"

send.mkdir(parents=True)
for src, name in zip(sel["path"], sel["phone_file"]):
    shutil.copyfile(src, send / name)
out_csv.parent.mkdir(parents=True, exist_ok=True)
cols = ["phone_file", "image_id", "real_or_fake", "family", "method", "skin_group", "group_id", "seed", "path"]
sel[cols].to_csv(out_csv, index=False)

print(pd.crosstab(sel["real_or_fake"], sel["skin_group"], margins=True))
print(sel["family"].value_counts().to_dict())
real = sel[sel["real_or_fake"] == "real"]
print("Real images sharing a group_id:", int(real["group_id"].duplicated(keep=False).sum()))
print("Files in send folder:", len(list(send.glob("*.png"))))
