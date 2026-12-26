"""02b_mst_label.py - label the MST sheet by clicking (methodology data step 12).

Annotator 1 (you, all 1,200 images):
  .\\venv\\Scripts\\python.exe src\\02b_mst_label.py
Annotator 2 (a second person, the 300 marked rows):
  .\\venv\\Scripts\\python.exe src\\02b_mst_label.py --annotator 2

Click a colour button (MST 1-10) or press 1-9, 0 = 10. Left arrow = go back.
Every click is saved at once; close the window any time and run again to continue.
Then run 02_skin_tone.py again to merge the labels and compute kappa.
"""
import argparse
import os
import tkinter as tk
from pathlib import Path

import pandas as pd
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "outputs" / "skin" / "mst_annotations.csv"
DISPLAY = 448
# Monk Skin Tone scale, tones 1-10 (compare with the official swatches at skintone.google)
MST = ["#f6ede4", "#f3e7db", "#f7ead0", "#eadaba", "#d7bd96",
       "#a07e56", "#825c43", "#604134", "#3a312a", "#292420"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", type=int, choices=[1, 2], default=1)
    args = ap.parse_args()
    col = f"mst_a{args.annotator}"

    df = pd.read_csv(SHEET)
    for c in ("mst_a1", "mst_a2"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    if args.annotator == 2:
        rows = list(df.index[df.second_annotator.astype(str).str.lower() == "true"])
    else:
        rows = list(df.index)
    state = {"pos": next((k for k, i in enumerate(rows) if pd.isna(df.at[i, col])), len(rows))}

    root = tk.Tk()
    root.title(f"MST labelling - annotator {args.annotator}")
    info = tk.Label(root, font=("Segoe UI", 12))
    info.pack(pady=4)
    img_lbl = tk.Label(root)
    img_lbl.pack()
    bar = tk.Frame(root)
    bar.pack(pady=6)

    def save():
        tmp = SHEET.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, SHEET)

    def show():
        p = state["pos"]
        done = int(df.loc[rows, col].notna().sum())
        if p >= len(rows):
            info.config(text=f"All {len(rows)} done ({done} labelled). You can close the window.")
            img_lbl.config(image="")
            return
        i = rows[p]
        im = Image.open(ROOT / df.at[i, "path"]).convert("RGB").resize((DISPLAY, DISPLAY), Image.BICUBIC)
        tkim = ImageTk.PhotoImage(im)
        img_lbl.config(image=tkim)
        img_lbl.image = tkim
        cur = df.at[i, col]
        info.config(text=f"Image {p + 1} of {len(rows)}   |   labelled: {done}   |   "
                         f"this image: {'-' if pd.isna(cur) else int(cur)}")

    def set_label(v):
        if state["pos"] >= len(rows):
            return
        df.at[rows[state["pos"]], col] = v
        save()
        state["pos"] += 1
        show()

    def back(_=None):
        state["pos"] = max(0, state["pos"] - 1)
        show()

    for v, colour in enumerate(MST, start=1):
        tk.Button(bar, text=str(v), width=4, height=2, bg=colour, fg="black" if v <= 5 else "white",
                  font=("Segoe UI", 11, "bold"), command=lambda v=v: set_label(v)).pack(side="left", padx=2)
    tk.Button(root, text="< Back", command=back).pack(pady=4)
    tk.Label(root, text="Keys: 1-9, 0 = 10, Left arrow = back. Official swatches: skintone.google",
             font=("Segoe UI", 9)).pack(pady=(0, 6))

    def key(e):
        if e.char and e.char in "123456789":
            set_label(int(e.char))
        elif e.char == "0":
            set_label(10)

    root.bind("<Key>", key)
    root.bind("<Left>", back)
    show()
    root.mainloop()


if __name__ == "__main__":
    main()
