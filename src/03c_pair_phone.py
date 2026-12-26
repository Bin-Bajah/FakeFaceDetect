from pathlib import Path
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

sel = pd.read_csv("outputs/phone/phone_selection.csv")
sent = [(r.phone_file, r.image_id, imagehash.phash(Image.open(r.path)), r.path) for r in sel.itertuples()]
rows, ok = [], True
for plat in ["whatsapp", "telegram"]:
    files = sorted(p for p in Path(f"data/phone/received_{plat}").rglob("*")
                   if p.suffix.lower() in (".jpg", ".jpeg") and not p.stem.endswith("_thumb"))
    found = []
    for q in files:
        with Image.open(q) as im:
            h, (w, ht) = imagehash.phash(im), im.size
        d = sorted((h - s, f, i) for f, i, s, _ in sent)
        found.append(dict(platform=plat, phone_file=d[0][1], image_id=d[0][2], distance=d[0][0],
                          second_distance=d[1][0], width=w, height=ht,
                          received_path=q.as_posix(), matched_by="phash"))
    t = pd.DataFrame(found)
    doubt = (t.distance == t.second_distance) | t.duplicated("image_id", keep=False)
    for n in t.index[doubt]:
        r = found[n]
        im = Image.open(r["received_path"]).convert("RGB")
        h, a = imagehash.phash(im), np.asarray(im, dtype=float)
        c = []
        for f, i, s, path in sent:
            if h - s <= r["distance"] + 2:
                b = np.asarray(Image.open(path).convert("RGB").resize(im.size), dtype=float)
                c.append((np.abs(a - b).mean(), f, i, h - s))
        _, f, i, d = min(c)
        r.update(phone_file=f, image_id=i, distance=d, matched_by="mae")
    t = pd.DataFrame(found)
    good = t[t.distance <= 8]
    print(plat, "files", len(files), "matched", len(good), "unique", good.image_id.nunique(),
          "by_mae", int((t.matched_by == "mae").sum()))
    print("distance counts", t.distance.value_counts().sort_index().to_dict())
    ok = ok and len(files) == 600 and len(good) == 600 and good.image_id.nunique() == 600
    rows += found

pd.DataFrame(rows).to_csv("outputs/phone/phone_pairs.csv", index=False)
if not ok:
    raise SystemExit("CHECK NEEDED: not one to one. No images harmonised.")
for r in rows:
    im = Image.open(r["received_path"]).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, top = (w - 256) // 2, (h - 256) // 2
    out = Path("data/phone/harmonised") / r["platform"] / (r["image_id"] + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    im.crop((l, top, l + 256, top + 256)).save(out)
print("OK: 600 + 600 harmonised")
