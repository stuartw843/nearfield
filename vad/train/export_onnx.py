"""Export the trained head to a streaming ONNX model: feats (1, n, 80) + states -> probs (1, n, 2) + new states."""
import sys
import numpy as np
import torch
from model import Head

ckpt, out = sys.argv[1], sys.argv[2]
c = torch.load(ckpt, map_location="cpu"); a = c["args"]
m = Head(nin=c["nin"], ch=a["ch"], hid=a["hid"]); m.load_state_dict(c["state"]); m.eval()


class Step(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, feats, s1, s2, h):
        return self.m.step(feats, s1, s2, h)


L = m.gru.num_layers
s1 = torch.zeros(1, c["nin"], m.p1); s2 = torch.zeros(1, a["ch"], m.p2); h = torch.zeros(L, 1, a["hid"])
x = torch.randn(1, 4, c["nin"]) * 3
torch.onnx.export(Step(m), (x, s1, s2, h), out, input_names=["feats", "s1", "s2", "h"],
                  output_names=["probs", "s1_out", "s2_out", "h_out"], dynamic_axes={"feats": {1: "n"}, "probs": {1: "n"}},
                  opset_version=17, dynamo=False)
# check: streaming ONNX in 4-frame steps == full-sequence torch
import onnxruntime as ort
s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
X = torch.randn(1, 200, c["nin"]) * 2 + m.mu
with torch.no_grad():
    ref = torch.sigmoid(m(X))[0].numpy()
st = {"s1": s1.numpy(), "s2": s2.numpy(), "h": h.numpy()}; outs = []
for i in range(0, 200, 4):
    o = s.run(None, {"feats": X[:, i:i + 4].numpy(), **st}); outs.append(o[0][0]); st = dict(zip(st, o[1:]))
print("max diff stream vs full:", np.abs(np.concatenate(outs) - ref).max())
