import ast, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm, open_clip
from PIL import Image
from sklearn.linear_model import LogisticRegression

torch.manual_seed(0)
ns = {"np": np}
tree = ast.parse(Path("app.py").read_text(encoding="utf-8"))
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "frequency_features"]
exec(compile(ast.Module(body=fn, type_ignores=[]), "app.py", "exec"), ns)
freq = ns["frequency_features"]

lst = Path("app_data/lists/manifest.csv")
lst = lst if lst.exists() else Path("outputs/manifest.csv")
paths = pd.read_csv(lst, low_memory=False).path.astype(str).str.replace("\\", "/", regex=False)
img = next(p for p in paths if Path(p).exists() and Image.open(p).size == (256, 256))
print("image:", img)

def timed(f):
    for _ in range(10):
        f()
    t = []
    for _ in range(100):
        a = time.perf_counter(); f(); t.append((time.perf_counter() - a) * 1000)
    return np.mean(t), np.std(t)

rows = []
def record(model, feat, pred):
    a, b = timed(feat), timed(pred)
    rows.append(dict(model=model, device="CPU", feature_ms=a[0], feature_std=a[1],
                     predict_ms=b[0], predict_std=b[1]))
    print(rows[-1], flush=True)

clip, _, prep = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained=None)
clip.eval()
store = {}
def hook(name):
    def h(m, i, o):
        store[name] = o[:, 0] if o.shape[1] == 257 else o[0]
    return h

class Gated(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.sem = nn.Sequential(nn.Linear(2048, d), nn.LayerNorm(d), nn.GELU())
        self.freq = nn.Sequential(nn.Linear(204, d), nn.LayerNorm(d), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 128), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(128, 1))
    def forward(self, s, f):
        s, f = self.sem(s), self.freq(f)
        g = self.gate(torch.cat([s, f], 1))
        return self.head(g * s + (1 - g) * f)

with torch.inference_mode():
    lr = LogisticRegression().fit(np.random.rand(20, 768), [0, 1] * 10)
    emb = lambda: clip.encode_image(prep(Image.open(img).convert("RGB"))[None]).numpy()
    e = emb()
    record("univfd", emb, lambda: lr.predict_proba(e))

    blocks = clip.visual.transformer.resblocks
    hooks = [blocks[11].register_forward_hook(hook("a")), blocks[15].register_forward_hook(hook("b"))]
    def features():
        clip.encode_image(prep(Image.open(img).convert("RGB"))[None])
        s = F.normalize(torch.cat([store["a"], store["b"]], 1), dim=1)
        return s, torch.from_numpy(freq(img))[None]
    s, f = features()
    net = Gated().eval()
    record("gated", features, lambda: torch.sigmoid(net(s, f)).item())
    for h in hooks:
        h.remove()

    for name, arch, size in [("mobilenet", "mobilenetv1_100", 224),
                             ("xception (low, middle, high)", "legacy_xception", 299)]:
        base = timm.create_model(arch, pretrained=False, num_classes=0).eval()
        def cnn_features(base=base, size=size):
            im = Image.open(img).convert("RGB").resize((size, size), Image.BILINEAR)
            x = torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].float() / 255
            return base(x)
        z = cnn_features()
        head = nn.Sequential(nn.Linear(z.shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 1)).eval()
        record(name, cnn_features, lambda head=head, z=z: torch.sigmoid(head(z)).item())

pd.DataFrame(rows).round(3).to_csv("outputs/efficiency/timing_cpu.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("torch threads:", torch.get_num_threads())
