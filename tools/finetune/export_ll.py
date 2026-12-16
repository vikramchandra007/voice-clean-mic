"""Write PyTorch DFN3-LL weights back into Voice's ONNX graphs (same graphs, only the numbers change)
and pack them as a model .tar.gz that libDF / Voice loads exactly like the shipped one.

Usage: python export_ll.py <orig_export_dir> <weights.pt> <out.tar.gz>
"""
import io
import os
import sys
import tarfile

import numpy as np
import onnx
import torch
from onnx import numpy_helper

SRC, PT, OUT = sys.argv[1:4]
sd = {k: v.detach().cpu().double().numpy() for k, v in torch.load(PT, map_location="cpu").items()}
EPS = 1e-5  # torch BatchNorm2d default eps (DeepFilterNet uses defaults)


def fold(conv_w, bn):
    g = sd[bn + ".weight"] / np.sqrt(sd[bn + ".running_var"] + EPS)
    w = conv_w * g.reshape(-1, *([1] * (conv_w.ndim - 1)))
    b = sd[bn + ".bias"] - sd[bn + ".running_mean"] * g
    return w, b


def gru_to_onnx(prefix, layer):
    wi, wh = sd[f"{prefix}.weight_ih_l{layer}"], sd[f"{prefix}.weight_hh_l{layer}"]
    bi, bh = sd[f"{prefix}.bias_ih_l{layer}"], sd[f"{prefix}.bias_hh_l{layer}"]
    H = wi.shape[0] // 3
    r, z, n = slice(0, H), slice(H, 2 * H), slice(2 * H, 3 * H)
    back = lambda a: np.concatenate([a[z], a[r], a[n]], 0)
    return back(wi)[None], back(wh)[None], np.concatenate([back(bi), back(bh)])[None]


class Graph:
    def __init__(self, name):
        self.name = name
        self.m = onnx.load(os.path.join(SRC, name + ".onnx"))
        self.inits = {t.name: t for t in self.m.graph.initializer}
        self.consts = {n.output[0]: n for n in self.m.graph.node if n.op_type == "Constant"}
        self.nodes = {n.name: n for n in self.m.graph.node}
        self.done = set()

    def set(self, tname, arr):
        if tname in self.inits:
            old = self.inits[tname]
            dt = numpy_helper.to_array(old).dtype
            shape = numpy_helper.to_array(old).shape
            arr = np.asarray(arr, dtype=dt).reshape(shape)
            old.CopyFrom(numpy_helper.from_array(arr, tname))
        else:
            node = self.consts[tname]
            for a in node.attribute:
                if a.name == "value":
                    old = numpy_helper.to_array(a.t)
                    arr = np.asarray(arr, dtype=old.dtype).reshape(old.shape)
                    a.t.CopyFrom(numpy_helper.from_array(arr, a.t.name))
        self.done.add(tname)

    def node_in(self, node, i):
        return self.nodes[node].input[i]

    def fused(self, prefix, conv_idx, bn_idx, node):
        w, b = fold(sd[f"{prefix}.{conv_idx}.weight"], f"{prefix}.{bn_idx}")
        self.set(self.node_in(node, 1), w)
        self.set(self.node_in(node, 2), b)

    def gru(self, prefix, layer, node):
        W, R, B = gru_to_onnx(prefix, layer)
        for i, a in zip((1, 2, 3), (W, R, B)):
            self.set(self.node_in(node, i), a)

    def bias_after(self, matmul_out, value):
        for n in self.m.graph.node:
            if n.op_type == "Add" and matmul_out in n.input:
                self.set([i for i in n.input if i != matmul_out][0], value)
                return
        raise KeyError(matmul_out)

    def bytes(self):
        return self.m.SerializeToString()


enc = Graph("enc")
enc.fused("enc.erb_conv0", 1, 2, "/erb_conv0/1/Conv")
for name, dw, pw in [("erb_conv1", "/erb_conv1/1/Conv", "/erb_conv1/2/Conv"),
                     ("erb_conv2", "/erb_conv2/Conv", "/erb_conv2/Conv_1"),
                     ("erb_conv3", "/erb_conv3/1/Conv", "/erb_conv3/2/Conv"),
                     ("df_conv0", "/df_conv0/1/Conv", "/df_conv0/2/Conv"),
                     ("df_conv1", "/df_conv1/Conv", "/df_conv1/Conv_1")]:
    enc.set(enc.node_in(dw, 1), sd[f"enc.{name}.1.weight"])
    enc.fused(f"enc.{name}", 2, 3, pw)
for k in ["df_fc_emb.0.weight", "emb_gru.linear_in.0.weight", "emb_gru.linear_out.0.weight"]:
    enc.set(k, sd["enc." + k])
enc.gru("enc.emb_gru.gru", 0, "/emb_gru/GRU")
enc.set("onnx::MatMul_450", sd["enc.lsnr_fc.0.weight"].T)
enc.bias_after("/lsnr_fc/0/MatMul_output_0", sd["enc.lsnr_fc.0.bias"])

erb = Graph("erb_dec")
for k in ["emb_gru.linear_in.0.weight", "emb_gru.linear_out.0.weight"]:
    erb.set(k, sd["erb_dec." + k])
erb.gru("erb_dec.emb_gru.gru", 0, "/emb_gru/GRU")
erb.gru("erb_dec.emb_gru.gru", 1, "/emb_gru/GRU_1")
erb.fused("erb_dec.conv3p", 0, 1, "/conv3p/0/Conv")
erb.set("convt3.1.weight", sd["erb_dec.convt3.1.weight"])
erb.fused("erb_dec.convt3", 2, 3, "/convt3/Conv_1")
erb.fused("erb_dec.conv2p", 0, 1, "/conv2p/Conv")
erb.set("convt2.0.weight", sd["erb_dec.convt2.0.weight"])
erb.fused("erb_dec.convt2", 1, 2, "/convt2/1/Conv")
erb.fused("erb_dec.conv1p", 0, 1, "/conv1p/Conv")
erb.set("convt1.0.weight", sd["erb_dec.convt1.0.weight"])
erb.fused("erb_dec.convt1", 1, 2, "/convt1/Conv")
erb.fused("erb_dec.conv0p", 0, 1, "/conv0p/Conv")
erb.fused("erb_dec.conv0_out", 1, 2, "/conv0_out/1/Conv")

dfd = Graph("df_dec")
dfd.set("df_convp.1.weight", sd["df_dec.df_convp.1.weight"])
dfd.fused("df_dec.df_convp", 2, 3, "/df_convp/df_convp.2/Conv")
dfd.set("df_gru.linear_in.0.weight", sd["df_dec.df_gru.linear_in.0.weight"])
for layer, node in enumerate(["/df_gru/gru/GRU", "/df_gru/gru/GRU_1", "/df_gru/gru/GRU_2"]):
    dfd.gru("df_dec.df_gru.gru", layer, node)
dfd.set("df_skip.weight", sd["df_dec.df_skip.weight"])
dfd.set("df_out.0.weight", sd["df_dec.df_out.0.weight"])
dfd.set("onnx::MatMul_408", sd["df_dec.df_fc_a.0.weight"].T)
dfd.bias_after("/df_fc_a/df_fc_a.0/MatMul_output_0", sd["df_dec.df_fc_a.0.bias"])

with tarfile.open(OUT, "w:gz") as tar:
    for name, data in [("config.ini", open(os.path.join(SRC, "config.ini"), "rb").read()),
                       ("enc.onnx", enc.bytes()), ("erb_dec.onnx", erb.bytes()), ("df_dec.onnx", dfd.bytes())]:
        ti = tarfile.TarInfo("tmp/export/" + name)
        ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))
print("wrote", OUT, "| tensors updated:", len(enc.done), len(erb.done), len(dfd.done))
