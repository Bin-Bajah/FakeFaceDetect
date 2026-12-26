import argparse, time, tkinter as tk
from pathlib import Path
import pandas as pd
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "skin" / "mst_v2"
MST = ["#f6ede4","#f3e7db","#f7ead0","#eadaba","#d7bd96",
       "#a07e56","#825c43","#604134","#3a312a","#292420"]

def make_tasks():
    old = pd.read_csv(ROOT / "outputs/skin/mst_annotations.csv")
    paths = old.path.str.replace("\\", "/", regex=False)
    m = pd.read_csv(ROOT / "outputs/manifest.csv", low_memory=False).set_index("path")
    assert len(paths) == 1200 and paths.is_unique and paths.isin(m.index).all()
    t = m.loc[paths, ["image_id", "split", "skin_group"]].reset_index()
    rs = pd.read_csv(ROOT / "outputs/skin/reenact_source_group.csv").set_index("image_id")
    t["skin_group"] = t.image_id.map(rs.source_skin_group).fillna(t.skin_group)
    print("split:", t.split.value_counts().to_dict())
    print("ITA groups:", t.skin_group.value_counts().to_dict())
    assert (t.split == "test").all(), "some images are not test images"
    double = pd.concat([t[t.skin_group == g].sample(100, random_state=2026)
                        for g in ["light", "medium", "dark"]])
    t["double"] = t.index.isin(double.index)
    t["pilot"] = t.index.isin(double.sample(50, random_state=2026).index)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "tasks.csv", index=False)

ap = argparse.ArgumentParser()
ap.add_argument("--annotator", type=int, choices=[1, 2], required=True)
ap.add_argument("--pilot", action="store_true")
a = ap.parse_args()
if not (OUT / "tasks.csv").exists():
    make_tasks()
t = pd.read_csv(OUT / "tasks.csv")
if a.annotator == 2:
    t = t[t.double]
t = t.sample(frac=1, random_state=2026 + a.annotator)
t = t.sort_values("pilot", ascending=False, kind="stable")
if a.pilot:
    t = t[t.pilot]
paths = list(t.path)
f = OUT / f"labels_a{a.annotator}.csv"
done = dict(pd.read_csv(f)[["path", "mst"]].values) if f.exists() else {}
pos = next((k for k, p in enumerate(paths) if p not in done), len(paths))

root = tk.Tk()
root.title(f"MST labelling - annotator {a.annotator}")
info = tk.Label(root, font=("Segoe UI", 12)); info.pack()
body = tk.Frame(root); body.pack()
pic = tk.Label(body); pic.pack(side="left", padx=8)
bar = tk.Frame(body); bar.pack(side="left", padx=8)

def show():
    if pos >= len(paths):
        info.config(text="Finished. Close the window."); pic.config(image=""); return
    im = Image.open(ROOT / paths[pos]).convert("RGB").resize((448, 448), Image.BICUBIC)
    pic.image = ImageTk.PhotoImage(im)
    pic.config(image=pic.image)
    info.config(text=f"Image {pos + 1} of {len(paths)}  |  this image: {done.get(paths[pos], '-')}")

def label(v):
    global pos
    if pos >= len(paths): return
    done[paths[pos]] = v
    pd.DataFrame({"path": list(done), "mst": list(done.values())}).to_csv(f, index=False)
    pos += 1; show()

def back(e=None):
    global pos
    pos = max(0, pos - 1); show()

for v, c in enumerate(MST, 1):
    tk.Button(bar, text=str(v), width=10, bg=c, fg="black" if v <= 5 else "white",
              command=lambda v=v: label(v)).pack(pady=1, ipady=6)
tk.Button(root, text="< Back", command=back).pack(pady=4)
root.bind("<Key>", lambda e: label(int(e.char) or 10) if e.char.isdigit() else None)
root.bind("<Left>", back)
show()
root.mainloop()
