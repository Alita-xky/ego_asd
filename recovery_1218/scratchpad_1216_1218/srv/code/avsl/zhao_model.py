"""Zhao et al. 2023, model/audio_visual_transformer_attention.py (AudioVisualTransformerAttention, gccphat=True),
re-typed line by line because the released repo misses model/transformer.py and model/position_encoding.py.
Only change: the audio patch conv takes 1 channel (one binaural GCC-PHAT pair) instead of 15 (6-mic array).
image ViT and audio ViT: hidden 192, 6 layers, 3 heads, MLP 768, random init (their ViTConfig, no pretrained weights);
audio: Conv2d(8x6 patches) + BatchNorm -> 23 x 8 = 184 tokens + CLS, sinusoid positions (n_position 185), dropout 0.1;
fusion: MultiHeadAttention(4 heads) over [audio CLS, image CLS]; head: fc1, fc2 -> 2 x 45 x 90 -> x2 upsample -> 2 x 90 x 180;
init: xavier_uniform on every parameter with dim > 1 (their _reset_parameters).
"""
import torch, torch.nn as nn
from transformers import ViTConfig, ViTModel
from .zhao_ref import PositionalEncoding, MultiHeadAttention
from .zhao_data import LAGS


def _vit():
    return ViTModel(ViTConfig(image_size=224, patch_size=16, num_channels=3, hidden_size=192, num_hidden_layers=6,
                              num_attention_heads=3, intermediate_size=768))


def _encode(v, x):
    if hasattr(v, 'encoder'):
        return v.encoder(x).last_hidden_state
    for layer in v.layers:                                   # transformers 5
        x = layer(x); x = x[0] if isinstance(x, tuple) else x
    return x


class AudioVisualTransformerAttention(nn.Module):
    def __init__(self, d_model=192, nhead=4, in_ch=1):
        super().__init__()
        self.position_enc = PositionalEncoding(d_model, n_position=23 * (LAGS // 6) + 1)       # 188 x LAGS map, 8 x 6 patches (+ CLS): 185 for 48 lags
        self.audio_split = nn.Sequential(nn.Conv2d(in_ch, d_model, kernel_size=(8, 6), stride=(8, 6)), nn.BatchNorm2d(d_model))
        self.image_model = _vit(); self.audio_model = _vit()
        self.audio_cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attention = MultiHeadAttention(n_head=nhead, d_model=d_model, d_k=d_model, d_v=d_model)
        self.fc1 = nn.Linear(d_model * 2, 4050); self.fc2 = nn.Linear(d_model * 2, 4050)
        self.Upsample = nn.Upsample(scale_factor=2); self.dropout = nn.Dropout(p=0.1)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, gcc, image):
        img = self.image_model(pixel_values=image).last_hidden_state
        a = self.audio_split(gcc)
        a = a.reshape(a.shape[0], a.shape[1], a.shape[2] * a.shape[3]).permute(0, 2, 1)
        a = torch.cat((self.audio_cls_token.expand(gcc.shape[0], -1, -1), a), dim=1)
        a = self.dropout(self.position_enc(a))
        a = self.audio_model.layernorm(_encode(self.audio_model, a))
        seq = torch.cat((a[:, 0, :].unsqueeze(1), img[:, 0, :].unsqueeze(1)), dim=1)
        out = self.attention(seq, seq, seq, None)
        out = torch.cat((out[:, 0, :], out[:, 1, :]), -1)
        o = torch.stack([self.fc1(out).reshape(-1, 45, 90), self.fc2(out).reshape(-1, 45, 90)], dim=1)
        return self.Upsample(o)
