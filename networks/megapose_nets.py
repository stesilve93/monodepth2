"""Monodepth2-based networks for the Megapose crop -> segmentation + depth pipeline.

Both networks are built from the unchanged monodepth2 ResnetEncoder and DepthDecoder:

    CropNet      ResnetEncoder -> DepthDecoder (logits)          coarse target mask on the full frame
                              \-> pooled features -> MLP          target box (cx, cy, log w, log h), fallback
    SegDepthNet  ResnetEncoder -> DepthDecoder (sigmoid disp)     relative depth (monodepth2 depth head)
                              \-> DepthDecoder (logits)           target mask
                              \-> pooled features + crop meta     log distance (absolute scale)

The depth head is exactly monodepth2's: its sigmoid output goes through layers.disp_to_depth, so the weights of a
monodepth2 model (models/mono_1024x320) can initialise the encoder and both decoders.
"""
import math
import os

import torch
import torch.nn as nn

from layers import disp_to_depth
from .depth_decoder import DepthDecoder
from .resnet_encoder import ResnetEncoder

SCALES = (0, 1, 2, 3)


def logit_decoder(num_ch_enc, scales=SCALES):
    """A monodepth2 DepthDecoder that outputs logits (no sigmoid) for segmentation."""
    dec = DepthDecoder(num_ch_enc, scales=scales, num_output_channels=1)
    dec.sigmoid = nn.Identity()
    return dec


def load_monodepth2(encoder, decoders, model_dir, device="cpu"):
    """Load a monodepth2 encoder.pth / depth.pth into `encoder` and into each decoder in `decoders`
    (a dict name -> (decoder, skip_output_conv)). Output convs are skipped when the head has another meaning."""
    enc_sd = torch.load(os.path.join(model_dir, "encoder.pth"), map_location=device, weights_only=True)
    enc_sd = {k: v for k, v in enc_sd.items() if k in encoder.state_dict()}
    encoder.load_state_dict(enc_sd)
    dec_sd = torch.load(os.path.join(model_dir, "depth.pth"), map_location=device, weights_only=True)
    for name, (dec, skip_out) in decoders.items():
        sd = {k: v for k, v in dec_sd.items() if not (skip_out and "decoder." in k and _is_out_conv(dec, k))}
        missing, unexpected = dec.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        print(f"  loaded monodepth2 weights into {name} (re-initialised: {len(missing)} tensors)")


def _is_out_conv(dec, key):
    """True if `key` (e.g. 'decoder.10.conv.weight') belongs to one of the decoder's output (dispconv) layers."""
    idx = int(key.split(".")[1])
    out_ids = {i for i, k in enumerate(dec.convs.keys()) if k[0] == "dispconv"}
    return idx in out_ids


class SegDepthNet(nn.Module):
    def __init__(self, num_layers=18, pretrained=True, use_seg=True, use_dist=True, meta_dim=3,
                 min_rel=0.1, max_rel=10.0, init_log_dist=math.log(35.0)):
        super().__init__()
        self.min_rel, self.max_rel = min_rel, max_rel
        self.encoder = ResnetEncoder(num_layers, pretrained)
        ch = self.encoder.num_ch_enc
        self.depth_decoder = DepthDecoder(ch, scales=SCALES)
        self.seg_decoder = logit_decoder(ch) if use_seg else None
        self.dist_head = None
        if use_dist:
            self.dist_head = nn.Sequential(nn.Linear(int(ch[-1]) + meta_dim, 256), nn.ReLU(inplace=True),
                                           nn.Linear(256, 1))
            nn.init.zeros_(self.dist_head[-1].weight)
            nn.init.constant_(self.dist_head[-1].bias, init_log_dist)

    def init_from_monodepth2(self, model_dir):
        decs = {"depth_decoder": (self.depth_decoder, False)}
        if self.seg_decoder is not None:
            decs["seg_decoder"] = (self.seg_decoder, True)
        load_monodepth2(self.encoder, decs, model_dir)

    def forward(self, image, meta=None):
        feats = self.encoder(image)
        out = {}
        for s, disp in self.depth_decoder(feats).items():
            out[("disp", s[1])] = disp
        if self.seg_decoder is not None:
            for s, logit in self.seg_decoder(feats).items():
                out[("seg", s[1])] = logit
        if self.dist_head is not None:
            pooled = feats[-1].mean(dim=(2, 3))
            out["log_dist"] = self.dist_head(torch.cat([pooled, meta.to(pooled.dtype)], 1)).squeeze(1)
        return out

    def rel_depth(self, disp):
        """monodepth2 sigmoid disparity -> relative depth in [min_rel, max_rel]."""
        return disp_to_depth(disp, self.min_rel, self.max_rel)[1]


class CropNet(nn.Module):
    def __init__(self, num_layers=18, pretrained=True, init_log_wh=math.log(0.3)):
        super().__init__()
        self.encoder = ResnetEncoder(num_layers, pretrained)
        ch = self.encoder.num_ch_enc
        self.seg_decoder = logit_decoder(ch)
        self.box_head = nn.Sequential(nn.Linear(int(ch[-1]), 256), nn.ReLU(inplace=True), nn.Linear(256, 4))
        nn.init.zeros_(self.box_head[-1].weight)
        with torch.no_grad():
            self.box_head[-1].bias.copy_(torch.tensor([0.0, 0.0, init_log_wh, init_log_wh]))

    def init_from_monodepth2(self, model_dir):
        load_monodepth2(self.encoder, {"seg_decoder": (self.seg_decoder, True)}, model_dir)

    def forward(self, image):
        feats = self.encoder(image)
        out = {("seg", s[1]): logit for s, logit in self.seg_decoder(feats).items()}
        raw = self.box_head(feats[-1].mean(dim=(2, 3)))
        # (cx, cy) in [0,1] of the frame, (log w, log h) relative to the frame size
        out["box"] = torch.cat([torch.sigmoid(raw[:, :2]), raw[:, 2:]], 1)
        return out
