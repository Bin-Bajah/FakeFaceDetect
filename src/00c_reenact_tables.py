import pandas as pd

src = pd.read_csv("data/liveportrait_upload/sources.csv")
fail = pd.read_csv("data/reenact/failed.csv")
man = pd.read_csv("data/reenact/manifest.csv")
pool = pd.read_csv("outputs/pool/pool.csv", low_memory=False)

src["failed"] = src.image_id.isin(fail.source_image_id)
src["accepted"] = src.image_id.isin(man.source_image_id)
assert (src.failed ^ src.accepted).all(), "some sources are both or neither"

t = src.groupby(["source", "skin_group"]).agg(tried=("image_id", "size"), rejected=("failed", "sum"),
                                              accepted=("accepted", "sum"))
t["rejected_pct"] = (100 * t.rejected / t.tried).round(2)
t.to_csv("outputs/reenact_rejection_table.csv")
print("REJECTION BY SOURCE AND SKIN\n", t.to_string())
for col in ["source", "skin_group"]:
    x = src.groupby(col).failed.agg(["size", "sum"])
    x["pct"] = (100 * x["sum"] / x["size"]).round(2)
    print("\nBY", col, "\n", x.to_string())

name = lambda s: s.astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-1]
man["key"], pool["key"] = name(man.file), name(pool.path)
m = pool[pool.family == "reenact"].merge(man[["key", "source_image_id"]], on="key", validate="one_to_one")
m = m.merge(src[["image_id", "skin_group"]].rename(columns={"image_id": "source_image_id"}), on="source_image_id")
s = m.groupby(["skin_group", "split"]).agg(source_faces=("source_image_id", "nunique"), frames=("key", "size"))
s.to_csv("outputs/reenact_split_table.csv")
print("\nFINAL, BY SKIN AND SPLIT (frames used:", len(m), ")\n", s.to_string())

print("\nERRORS, final\n", fail.error.str[:70].value_counts().to_string())

g = pool[pool.family == "gan"]
p = g.rel_path.str.replace("\\", "/", regex=False).str.lower()
print("\nGAN CHECK | rows:", len(g), "| labels:", g.label.unique().tolist(),
      "| sources:", g.source.unique().tolist(), "| in a 'fake' folder:", int(p.str.contains("/fake/").sum()))
r = pool[(pool.source == "140k") & (pool.label == 0)]
q = r.rel_path.str.replace("\\", "/", regex=False).str.lower()
print("140k real | rows:", len(r), "| in a 'real' folder:", int(q.str.contains("/real/").sum()))
