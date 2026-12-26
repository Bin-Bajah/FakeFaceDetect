import sys, tkinter as tk
from pathlib import Path
import pandas as pd
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/skin/mst_annotator2"
OUT.mkdir(parents=True, exist_ok=True)
MST = ["#f6ede4","#f3e7db","#f7ead0","#eadaba","#d7bd96",
       "#a07e56","#825c43","#604134","#3a312a","#292420"]
mode = sys.argv[1]
assert mode in ("practice", "main")
listfile = OUT / f"{mode}_list.csv"
if not listfile.exists():
    t = pd.read_csv(ROOT / "outputs/skin/mst_v2/tasks.csv")
    if mode == "practice":
        m = pd.read_csv(ROOT / "outputs/manifest.csv", low_memory=False)
        m["path"] = m.path.str.replace("\\", "/", regex=False)
        m = m[~m.path.isin(t.path) & ~m.image_id.isin(t.image_id) & (m.split == "train")]
        m = m[m.path.map(lambda p: (ROOT / p).exists())]
        s = pd.concat([m[m.skin_group == g].sample(n, random_state=2030)
                       for g, n in [("light", 17), ("medium", 17), ("dark", 16)]])
    else:
        s = t[t.double]
        assert len(s) == 300
    s.sample(frac=1, random_state=2031)[["path"]].to_csv(listfile, index=False)
paths = list(pd.read_csv(listfile).path)
f = OUT / f"{mode}_labels.csv"
done = dict(pd.read_csv(f)[["path", "mst"]].values) if f.exists() else {}
pos = next((k for k, p in enumerate(paths) if p not in done), len(paths))

root = tk.Tk()
root.title(f"MST labelling - annotator 2 - {mode}")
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
