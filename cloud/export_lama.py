"""Developer tool (run once, needs torch + onnx): rebuild LaMa as an ONNX graph without its weights.

The cloud version runs LaMa with onnxruntime, because torch is too big and slow to start there. This
writes two small files that are committed: `lama.graph.onnx` (the graph, weights left out) and
`lama.weights.json` (where each weight sits inside big-lama.pt). `vercel_build.py` joins them with
the real weights at deploy time, so the 200 MB model never has to live in git.

    uv run --with torch --with onnx python cloud/export_lama.py models/big-lama.pt
"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import onnx
import torch
from torch import nn

HERE = Path(__file__).parent


def dft_tables(h, w):
    """cos/sin matrices for a 2-D real FFT. At 1/8 resolution they are tiny (≤128), so plain matrix
    products replace the FFT ops that onnxruntime lacks."""
    def table(n, k):
        a = (torch.arange(n)[:, None] * torch.arange(k)[None, :]) % n
        a = a.float() * (2 * torch.pi / n)
        return torch.cos(a), torch.sin(a)

    f = w // 2 + 1
    ch, sh = table(h, h)
    cw, sw = table(w, f)
    k = torch.arange(f)
    # every bin but DC (and Nyquist when the width is even) stands for itself and its mirror image
    weight = 2.0 - (k == 0).float() - (2 * k == w).float()
    norm = 1.0 / torch.sqrt((h * w) * torch.ones(1))
    return ch, sh, cw, sw, weight, norm


class FourierUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv_layer = nn.Conv2d(c * 2, c * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c * 2)

    def forward(self, x, t):
        ch, sh, cw, sw, weight, norm = t
        re, im = x @ cw, -(x @ sw)
        re, im = (ch @ re + sh @ im) * norm, (ch @ im - sh @ re) * norm
        b, c, h, f = re.shape
        y = torch.stack([re, im], 2).reshape(b, c * 2, h, f)  # channels interleaved: re0, im0, re1…
        y = torch.relu(self.bn(self.conv_layer(y))).reshape(b, c, 2, h, f)
        re, im = y[:, :, 0], y[:, :, 1]
        re, im = ch @ re - sh @ im, ch @ im + sh @ re
        return ((re * weight) @ cw.T - (im * weight) @ sw.T) * norm


class Spectral(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(i, o // 2, 1, bias=False), nn.BatchNorm2d(o // 2), nn.ReLU())
        self.fu = FourierUnit(o // 2)
        self.conv2 = nn.Conv2d(o // 2, o, 1, bias=False)

    def forward(self, x, t):
        x = self.conv1(x)
        return self.conv2(x + self.fu(x, t))


def conv(i, o, k, stride=1, pad=0):
    return nn.Conv2d(i, o, k, stride, pad, bias=False, padding_mode="reflect")


class FFC(nn.Module):
    def __init__(self, il, ig, ol, og, k, stride=1, pad=0):
        super().__init__()
        self.convl2l = conv(il, ol, k, stride, pad)
        if og:
            self.convl2g = conv(il, og, k, stride, pad)
        if ig:
            self.convg2l = conv(ig, ol, k, stride, pad)
        if ig and og:
            self.convg2g = Spectral(ig, og)

    def forward(self, l, g, t):
        a = self.convl2l(l)
        if g is not None:
            a = a + self.convg2l(g)
        if not hasattr(self, "convl2g"):
            return a, None
        b = self.convl2g(l)
        return a, b if g is None else b + self.convg2g(g, t)


class Block(nn.Module):
    def __init__(self, il, ig, ol, og, k, stride=1, pad=0):
        super().__init__()
        self.ffc = FFC(il, ig, ol, og, k, stride, pad)
        self.bn_l = nn.BatchNorm2d(ol)
        if og:
            self.bn_g = nn.BatchNorm2d(og)

    def forward(self, l, g=None, t=None):
        l, g = self.ffc(l, g, t)
        return torch.relu(self.bn_l(l)), None if g is None else torch.relu(self.bn_g(g))


class Res(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = Block(128, 384, 128, 384, 3, 1, 1)
        self.conv2 = Block(128, 384, 128, 384, 3, 1, 1)

    def forward(self, l, g, t):
        a, b = self.conv2(*self.conv1(l, g, t), t)
        return l + a, g + b


class Lama(nn.Module):
    def __init__(self):
        super().__init__()
        m = {0: nn.ReflectionPad2d(3), 1: Block(4, 0, 64, 0, 7), 2: Block(64, 0, 128, 0, 3, 2, 1),
             3: Block(128, 0, 256, 0, 3, 2, 1), 4: Block(256, 0, 128, 384, 3, 2, 1)}
        m |= {i: Res() for i in range(5, 23)}
        for i, (a, b) in zip((24, 27, 30), ((512, 256), (256, 128), (128, 64))):
            m |= {i: nn.ConvTranspose2d(a, b, 3, 2, 1, 1), i + 1: nn.BatchNorm2d(b), i + 2: nn.ReLU()}
        m |= {33: nn.ReflectionPad2d(3), 34: nn.Conv2d(64, 3, 7)}
        self.model = nn.ModuleDict({str(k): v for k, v in m.items()})

    def forward(self, image, mask):
        x = torch.cat([image * (1 - mask), mask], 1)
        l = self.model["0"](x)
        for i in range(1, 4):
            l, _ = self.model[str(i)](l)
        l, g = self.model["4"](l)
        t = dft_tables(l.shape[2], l.shape[3])
        for i in range(5, 23):
            l, g = self.model[str(i)](l, g, t)
        x = torch.cat([l, g], 1)
        for i in range(24, 35):
            x = self.model[str(i)](x)
        return mask * torch.sigmoid(x) + (1 - mask) * image


def main(pt: str) -> None:
    script = torch.jit.load(pt, map_location="cpu").eval()
    state = {k.removeprefix("model.generator."): v for k, v in script.state_dict().items()}
    net = Lama().eval()
    net.load_state_dict(state, strict=True)
    x, m = torch.rand(1, 3, 200, 264), torch.zeros(1, 1, 200, 264)
    m[:, :, 60:120, 80:180] = 1
    with torch.no_grad():
        print("max difference from the original:", float((net(x, m) - script(x, m)).abs().max()))
        tmp = Path(tempfile.mkdtemp()) / "full.onnx"
        axes = {n: {2: "h", 3: "w"} for n in ("image", "mask", "output")}
        torch.onnx.export(net, (x, m), str(tmp), opset_version=17, input_names=["image", "mask"],
                          output_names=["output"], dynamic_axes=axes, do_constant_folding=False,
                          keep_initializers_as_inputs=False, dynamo=False)

    # Which file inside big-lama.pt holds each weight? Match by content.
    archive = zipfile.ZipFile(pt)
    by_bytes: dict[bytes, str] = {}
    for info in archive.infolist():
        if "/data/" in info.filename:
            by_bytes[archive.read(info)] = info.filename
    model, table, offset = onnx.load(str(tmp)), [], 0
    for init in model.graph.initializer:
        raw = init.raw_data
        if len(raw) < 1024 or raw not in by_bytes:
            continue
        table.append({"entry": by_bytes[raw], "size": len(raw)})
        init.ClearField("raw_data")
        init.data_location = onnx.TensorProto.EXTERNAL
        for key, value in (("location", "lama.weights"), ("offset", offset), ("length", len(raw))):
            init.external_data.add(key=key, value=str(value))
        offset += len(raw)
    (HERE / "lama.graph.onnx").write_bytes(model.SerializeToString())
    (HERE / "lama.weights.json").write_text(json.dumps(table))
    print(f"{len(table)} weights, {offset / 1e6:.0f} MB outside the graph")


if __name__ == "__main__":
    main(sys.argv[1])
