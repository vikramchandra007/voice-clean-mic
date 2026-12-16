"""Load Voice's shipped DeepFilterNet3-LL ONNX weights into DeepFilterNet's PyTorch model and prove
the two compute the same thing (so fine-tuning starts from exactly what Voice runs today).

BatchNorm layers were folded into the preceding 1x1/kxk convs at export; here the folded weights go
into the conv and the BatchNorm is set to an exact identity carrying the folded bias.
ONNX GRU gate order is (z, r, h); PyTorch's is (r, z, n); linear_before_reset=1 == PyTorch GRU.
"""
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from df.config import config

D = sys.argv[1]  # folder with enc.onnx, erb_dec.onnx, df_dec.onnx, config.ini
config.load(D + "/config.ini", allow_defaults=True)
from df.deepfilternet3 import init_model  # noqa: E402


def tensors(path):
    m = onnx.load(path)
    t = {x.name: numpy_helper.to_array(x) for x in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    t[n.output[0]] = numpy_helper.to_array(a.t)
    nodes = {n.name: n for n in m.graph.node}
    return m, t, nodes


def gru_to_torch(W, R, B):
    H = W.shape[1] // 3
    z, r, h = (slice(0, H), slice(H, 2 * H), slice(2 * H, 3 * H))
    reorder = lambda a: np.concatenate([a[r], a[z], a[h]], 0)
    return reorder(W[0]), reorder(R[0]), reorder(B[0, : 3 * H]), reorder(B[0, 3 * H:])


def bias_after(m, t, matmul_out):
    for n in m.graph.node:
        if n.op_type == "Add" and matmul_out in n.input:
            other = [i for i in n.input if i != matmul_out][0]
            return t[other]
    raise KeyError(matmul_out)


def load(model):
    sd = model.state_dict()
    new = {}

    def put(k, v):
        v = torch.as_tensor(np.ascontiguousarray(v), dtype=sd[k].dtype)
        assert tuple(v.shape) == tuple(sd[k].shape), (k, v.shape, sd[k].shape)
        new[k] = v

    def fused(prefix, conv_idx, bn_idx, node, t, nodes):
        n = nodes[node]
        put(f"{prefix}.{conv_idx}.weight", t[n.input[1]])
        b = t[n.input[2]]
        bn = f"{prefix}.{bn_idx}"
        put(bn + ".weight", np.ones_like(b))
        put(bn + ".bias", b)
        put(bn + ".running_mean", np.zeros_like(b))
        eps = dict(model.named_modules())[bn].eps
        put(bn + ".running_var", np.full_like(b, 1 - eps))

    def gru(prefix, layer, node, t, nodes):
        n = nodes[node]
        wi, wh, bi, bh = gru_to_torch(t[n.input[1]], t[n.input[2]], t[n.input[3]])
        put(f"{prefix}.weight_ih_l{layer}", wi)
        put(f"{prefix}.weight_hh_l{layer}", wh)
        put(f"{prefix}.bias_ih_l{layer}", bi)
        put(f"{prefix}.bias_hh_l{layer}", bh)

    # ---- encoder
    m, t, nd = tensors(D + "/enc.onnx")
    fused("enc.erb_conv0", 1, 2, "/erb_conv0/1/Conv", t, nd)
    for name, dw, pw in [("erb_conv1", "/erb_conv1/1/Conv", "/erb_conv1/2/Conv"),
                         ("erb_conv2", "/erb_conv2/Conv", "/erb_conv2/Conv_1"),
                         ("erb_conv3", "/erb_conv3/1/Conv", "/erb_conv3/2/Conv"),
                         ("df_conv0", "/df_conv0/1/Conv", "/df_conv0/2/Conv"),
                         ("df_conv1", "/df_conv1/Conv", "/df_conv1/Conv_1")]:
        put(f"enc.{name}.1.weight", t[nd[dw].input[1]])
        fused(f"enc.{name}", 2, 3, pw, t, nd)
    for k in ["df_fc_emb.0.weight", "emb_gru.linear_in.0.weight", "emb_gru.linear_out.0.weight"]:
        put("enc." + k, t[k])
    gru("enc.emb_gru.gru", 0, "/emb_gru/GRU", t, nd)
    put("enc.lsnr_fc.0.weight", t["onnx::MatMul_450"].T)
    put("enc.lsnr_fc.0.bias", bias_after(m, t, "/lsnr_fc/0/MatMul_output_0").reshape(-1))

    # ---- ERB decoder
    m, t, nd = tensors(D + "/erb_dec.onnx")
    for k in ["emb_gru.linear_in.0.weight", "emb_gru.linear_out.0.weight"]:
        put("erb_dec." + k, t[k])
    gru("erb_dec.emb_gru.gru", 0, "/emb_gru/GRU", t, nd)
    gru("erb_dec.emb_gru.gru", 1, "/emb_gru/GRU_1", t, nd)
    fused("erb_dec.conv3p", 0, 1, "/conv3p/0/Conv", t, nd)
    put("erb_dec.convt3.1.weight", t["convt3.1.weight"])
    fused("erb_dec.convt3", 2, 3, "/convt3/Conv_1", t, nd)
    fused("erb_dec.conv2p", 0, 1, "/conv2p/Conv", t, nd)
    put("erb_dec.convt2.0.weight", t["convt2.0.weight"])
    fused("erb_dec.convt2", 1, 2, "/convt2/1/Conv", t, nd)
    fused("erb_dec.conv1p", 0, 1, "/conv1p/Conv", t, nd)
    put("erb_dec.convt1.0.weight", t["convt1.0.weight"])
    fused("erb_dec.convt1", 1, 2, "/convt1/Conv", t, nd)
    fused("erb_dec.conv0p", 0, 1, "/conv0p/Conv", t, nd)
    fused("erb_dec.conv0_out", 1, 2, "/conv0_out/1/Conv", t, nd)

    # ---- DF decoder
    m, t, nd = tensors(D + "/df_dec.onnx")
    put("df_dec.df_convp.1.weight", t["df_convp.1.weight"])
    fused("df_dec.df_convp", 2, 3, "/df_convp/df_convp.2/Conv", t, nd)
    put("df_dec.df_gru.linear_in.0.weight", t["df_gru.linear_in.0.weight"])
    for layer, node in enumerate(["/df_gru/gru/GRU", "/df_gru/gru/GRU_1", "/df_gru/gru/GRU_2"]):
        gru("df_dec.df_gru.gru", layer, node, t, nd)
    put("df_dec.df_skip.weight", t["df_skip.weight"])
    put("df_dec.df_out.0.weight", t["df_out.0.weight"])
    put("df_dec.df_fc_a.0.weight", t["onnx::MatMul_408"].T)
    put("df_dec.df_fc_a.0.bias", bias_after(m, t, "/df_fc_a/df_fc_a.0/MatMul_output_0").reshape(-1))

    missing = [k for k in sd if k not in new and not k.endswith("num_batches_tracked") and k != "mask.erb_inv_fb"]
    print("loaded", len(new), "tensors; not covered:", missing)
    sd.update(new)
    model.load_state_dict(sd)
    return model


if __name__ == "__main__":
    import onnxruntime as ort
    model = load(init_model().cpu()).eval().cpu()
    torch.save(model.state_dict(), sys.argv[2])
    # ---- verify sub-networks against ONNX Runtime on real-looking features
    rng = np.random.default_rng(0)
    S = 200
    feat_erb = (rng.standard_normal((1, 1, S, 32)) * 0.5 - 1).astype(np.float32)
    feat_spec = (rng.standard_normal((1, 2, S, 96)) * 0.3).astype(np.float32)
    enc = ort.InferenceSession(D + "/enc.onnx")
    eo = dict(zip([o.name for o in enc.get_outputs()], enc.run(None, {"feat_erb": feat_erb, "feat_spec": feat_spec})))
    with torch.no_grad():
        te = model.enc(torch.from_numpy(feat_erb), torch.from_numpy(feat_spec))
    names = ["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"]
    worst = 0.0
    for n, v in zip(names, te):
        d = float(np.max(np.abs(v.numpy() - eo[n])))
        worst = max(worst, d)
        print(f"enc.{n}: max |diff| {d:.2e} (scale {float(np.max(np.abs(eo[n]))):.2f})")
    erb = ort.InferenceSession(D + "/erb_dec.onnx")
    mo = erb.run(None, {k: eo[k] for k in ["emb", "e3", "e2", "e1", "e0"]})[0]
    dfd = ort.InferenceSession(D + "/df_dec.onnx")
    co = dfd.run(None, {"emb": eo["emb"], "c0": eo["c0"]})[0]
    with torch.no_grad():
        e = {k: torch.from_numpy(eo[k]) for k in names}
        tm = model.erb_dec(e["emb"], e["e3"], e["e2"], e["e1"], e["e0"])
        tc = model.df_dec(e["emb"], e["c0"])
        tc = tc[0] if isinstance(tc, tuple) else tc
    d1 = float(np.max(np.abs(tm.numpy() - mo)))
    d2 = float(np.max(np.abs(tc.numpy().reshape(co.shape) - co)))
    print(f"erb_dec mask: max |diff| {d1:.2e};  df_dec coefs: max |diff| {d2:.2e} (shapes {tuple(tc.shape)} vs {co.shape})")
    print("VERDICT:", "MATCH" if max(worst, d1, d2) < 1e-3 else "MISMATCH")
