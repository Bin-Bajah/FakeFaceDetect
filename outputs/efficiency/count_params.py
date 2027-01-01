import torch.nn as nn, timm, open_clip, pandas as pd
rows = []
def add(name, m, train=None):
    total = sum(p.numel() for p in m.parameters())
    rows.append((name, total, total if train is None else train))
d = 256
add("gated_fusion_head", nn.ModuleList([
    nn.Linear(2048, d), nn.LayerNorm(d), nn.Linear(204, d), nn.LayerNorm(d),
    nn.Linear(2 * d, d), nn.Linear(d, 128), nn.Linear(128, 1)]))
clip = open_clip.create_model("ViT-L-14-quickgelu", pretrained=None)
add("clip_image_encoder_frozen", clip.visual, 0)
flows = {"low": ["conv1", "bn1", "conv2", "bn2", "block1", "block2", "block3"],
         "middle": [f"block{i}" for i in range(4, 12)],
         "high": ["block12", "conv3", "bn3", "conv4", "bn4"]}
for name in ["mobilenet", "xception_low", "xception_middle", "xception_high"]:
    arch = "mobilenetv1_100" if name == "mobilenet" else "legacy_xception"
    base = timm.create_model(arch, pretrained=False, num_classes=0)
    if name != "mobilenet":
        for n, p in base.named_parameters():
            p.requires_grad = n.split(".")[0] in flows[name.split("_")[1]]
    n_out = 1024 if name == "mobilenet" else 2048
    net = nn.Sequential(base, nn.Linear(n_out, 256), nn.Linear(256, 1))
    add(name, net, sum(p.numel() for p in net.parameters() if p.requires_grad))
t = pd.DataFrame(rows, columns=["model", "total_parameters", "trainable_parameters"])
t.to_csv("outputs/efficiency/parameters.csv", index=False)
print(t.to_string(index=False))
