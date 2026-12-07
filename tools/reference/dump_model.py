"""Dump every intermediate tensor of the reference PyTorch model (nano_tts.py) for a few inputs, so the C# port can be
checked layer by layer. Usage:

    python dump_model.py <folder with nano_tts.py, config.json, nano-tts.safetensors, voices.safetensors, frontend/> <out dir>

Writes <out>/<case>.safetensors per case. The committed fixtures were made from a folder prepared by widen_data.py, so
the reference runs on the same float16 weights as the packages. Every layer's input is the reference's own previous output, so the C# tests
can feed it in and compare each layer on its own.
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

folder, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, folder)
import nano_tts as nt  # noqa: E402

os.makedirs(out, exist_ok=True)
torch.set_num_threads(1)
VOICES = load_file(os.path.join(folder, 'voices.safetensors'))
tts = nt.load(folder)
tts.voice = lambda name: VOICES[name][:, None, :]

CASES = [
    ('hello_af_heart', 'Hello there!', 'af_heart', 1.0, 0),
    ('question_bm_george', 'Is it nine?', 'bm_george', 1.2, 7),
]


def f(t):
    return t.detach().float().contiguous().cpu()


@torch.no_grad()
def dump(name, text, voice, speed, seed):
    D = {}
    (ids, tags, row), = tts.processor(text, voice)
    ids_t, tags_t = torch.tensor([ids]), torch.tensor([tags])
    D['ids'], D['tags'] = torch.tensor(ids, dtype=torch.float32), torch.tensor(tags, dtype=torch.float32)
    D['style'] = f(row[0])
    D['speed'] = torch.tensor([speed], dtype=torch.float32)
    D['seed'] = torch.tensor([seed], dtype=torch.float32)
    s_dec, s_pro = row[:, :128], row[:, 128:]

    # ---- text side, encode
    T = tts.text
    st = T.style(s_pro)[:, None].chunk(2, -1)
    D['text.st_g'], D['text.st_b'] = f(st[0][0, 0]), f(st[1][0, 0])
    x = T.emb(ids_t) + T.tag(tags_t)
    D['text.x0'] = f(x[0])
    for i, c in enumerate(T.convs):
        x = c(x, st)
        D[f'text.conv{i}'] = f(x[0])
    bnd = (ids_t == nt.SPACE) | (ids_t[..., None] == torch.tensor(nt.PUNCT)).any(-1)
    wid = torch.cumsum(bnd.long(), 1) + torch.cumsum(bnd.roll(1, 1).long() * (torch.arange(ids_t.shape[1]) > 0), 1)
    D['text.wid'] = wid[0].float()
    B, n, d = x.shape
    idx = wid[..., None].expand(-1, -1, d)
    cnt = x.new_zeros(B, 2 * n).scatter_add_(1, wid, torch.ones_like(x[..., 0]))
    w = x.new_zeros(B, 2 * n, d).scatter_add_(1, idx, T.word_in(x)) / cnt.clamp_min(1)[..., None]
    keep = (cnt[0] > 0).nonzero()[:, 0]
    w = w.index_select(1, keep)
    D['text.words'] = f(w[0])
    # attention internals for the first repeat
    A = T.attn
    xa = w + A.step.weight[0]
    D['attn0.n1'] = f(A.n1(xa, st)[0])
    q, k, v = A.qkv(A.n1(xa, st)).unflatten(-1, (3, A.heads, -1)).permute(2, 0, 3, 1, 4)
    D['attn0.q'], D['attn0.k'], D['attn0.v'] = f(q[0]), f(k[0]), f(v[0])
    att = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
    D['attn0.sdpa'] = f(att[0])
    for i in range(T.word_reps):
        w = A(w, st, i)
        D[f'text.word_attn{i}'] = f(w[0])
    full = x.new_zeros(B, 2 * n, d).index_copy(1, keep, w)
    x = x + T.word_out(torch.gather(full, 1, idx))
    D['text.x_words'] = f(x[0])
    for i in range(T.phone_reps):
        x = A(x, st, T.word_reps + i)
        D[f'text.phone_attn{i}'] = f(x[0])
    feat = T.feat(x).transpose(1, 2)
    D['text.feat'] = f(feat[0])
    D['text.logdur'] = f(T.dur(x).squeeze(-1)[0])
    dur = torch.round(T.dur(x).squeeze(-1).exp() / speed).clamp(min=1).long()
    D['text.dur'] = dur[0].float()
    # ---- text side, prosody (same code as TextSide.prosody, with dumps)
    h = x
    Tn = int(dur.sum(1).max())
    ends = dur.cumsum(1)
    t = torch.arange(Tn)
    aln = ((t[None, :, None] < ends[:, None]) & (t[None, :, None] >= (ends - dur)[:, None])).float()
    ph = (ends[:, None, :] <= t[None, :, None]).sum(-1).repeat_interleave(2, 1)
    on = (ph < ends.shape[1]).float()[..., None]
    ph = ph.clamp(max=ends.shape[1] - 1)
    take = lambda v: torch.gather(v, 1, ph[..., None].expand(-1, -1, v.shape[-1])) * on
    t2 = torch.arange(2 * Tn, dtype=torch.float)
    start, length = take(2 * (ends - dur).float()[..., None]), take(2 * dur.float()[..., None])
    frac = ((t2[None, :, None] + 0.5 - start) / length.clamp_min(1)).clamp(0, 1)
    p = take(T.lines(h))
    f0l = p[..., 0:1] + (p[..., 1:2] - p[..., 0:1]) * frac
    Nl = p[..., 2:3] + (p[..., 3:4] - p[..., 2:3]) * frac
    D['pros.lines'] = f(T.lines(h)[0])
    D['pros.frac'], D['pros.f0_line'], D['pros.N_line'] = f(frac[0, :, 0]), f(f0l[0, :, 0]), f(Nl[0, :, 0])
    fst = T.fstyle(s_pro)[:, None].chunk(2, -1)
    xf = T.fin(torch.cat([take(h), f0l, Nl, frac], -1))
    D['pros.fin'] = f(xf[0])
    for i, c in enumerate(T.frames):
        xf = c(xf, fst)
        D[f'pros.frames{i}'] = f(xf[0])
    r = T.fout(xf)
    f0, N = (f0l[..., 0] + r[..., 0]) * 100, Nl[..., 0] + r[..., 1]
    asr = feat @ aln.transpose(1, 2)
    D['pros.f0'], D['pros.N'], D['pros.asr'] = f(f0[0]), f(N[0]), f(asr[0])
    feat2, f02, N2 = T(ids_t, tags_t, s_pro, speed)
    assert torch.allclose(feat2, asr) and torch.allclose(f02, f0) and torch.allclose(N2, N)

    # ---- mapper
    M = tts.mapper
    xm = M.inp(torch.cat([F.interpolate(asr, size=f0.shape[-1], mode='nearest'), nt._prosody(f0, N)], 1))
    D['map.inp'] = f(xm[0])
    for i, b in enumerate(M.blocks):
        xm = b(xm, s_dec)
        D[f'map.block{i}'] = f(xm[0])
    m = M(asr, f0, N, s_dec)
    D['map.out'] = f(m[0])

    # ---- renderer
    R = tts.renderer
    F0b = R._bend(m, f0)
    D['ren.f0_bend_raw'] = f(R.f0_bend(m)[0, 0])
    D['ren.F0'] = f(F0b[0])
    L = F0b.shape[-1] * 300
    D['ren.f0_up'] = f(nt.upsample(F0b, 300)[0])
    pulse = nt.pulse_train(F0b)
    torch.manual_seed(seed)
    noise = torch.randn(1, L)
    jit = nt.creak_jitter(1, L)
    creak = nt.creak_train(F0b, R.creak, R.creak_hi, x=jit)
    D['ren.pulse'], D['ren.noise'], D['ren.jitter'], D['ren.creak'] = f(pulse[0]), f(noise[0]), f(jit[0]), f(creak[0])
    b = R.stft.bins
    Hr, Hi = R.stft(pulse)
    Nr, Ni = R.nstft(noise * 0.1)
    Tst = Hr.shape[-1]
    D['ren.Hr'], D['ren.Hi'], D['ren.Nr'], D['ren.Ni'] = f(Hr[0]), f(Hi[0]), f(Nr[0]), f(Ni[0])
    logmag = 0.5 * torch.log(Hr ** 2 + Hi ** 2 + 1e-4) - math.log(R.h_scale)
    D['ren.logmag'] = f(logmag[0])
    Cr, Ci = R.stft(creak)
    D['ren.Cr'], D['ren.Ci'] = f(Cr[0]), f(Ci[0])
    Hr, Hi = Hr + Cr, Hi + Ci
    cond = R.cond(m, F0b, N, Tst)
    D['ren.cond'] = f(cond[0])
    xr = R.inp(torch.cat([cond, logmag / 4], 1))
    D['ren.inp'] = f(xr[0])
    for i, blk in enumerate(R.blocks):
        xr = blk(xr, s_dec)
        D[f'ren.block{i}'] = f(xr[0])
    hh = R.head(R.norm(xr.transpose(1, 2), s_dec)).transpose(1, 2)
    D['ren.head'] = f(hh[0])
    lg = hh[:, :b]
    i0 = int(2000 * R.stft.n_fft / nt.SR)
    lg = torch.cat([lg[:, :i0], nt._pool(lg[:, i0:], R.harm_fsmooth, 1)], 1)
    gh = torch.exp(lg.clamp(max=8) - 3) / R.h_scale
    gn = torch.exp(hh[:, 2 * b:].clamp(max=8) - 3) / R.n_scale
    D['ren.gh'], D['ren.gn'] = f(gh[0]), f(gn[0])
    c, sn = torch.cos(hh[:, b:2 * b]), torch.sin(hh[:, b:2 * b])
    Hr, Hi = Hr * c - Hi * sn, Hr * sn + Hi * c
    g = gn.view(-1, R.sub, R.nstft.bins, Tst).permute(0, 2, 3, 1).reshape(-1, R.nstft.bins, Tst * R.sub)
    g = g[..., R.sub // 2:R.sub // 2 + Nr.shape[-1]]
    alpha, lo, width, frames = R.sharpen
    lgn = torch.log(g + 1e-12)
    dd = lgn - nt._pool(lgn, int(width), 1)
    dd = nt._pool(dd, int(frames), 2)
    onb = (torch.arange(R.nstft.bins) * nt.SR / R.nstft.n_fft >= lo).float()[None, :, None]
    g = torch.exp(lgn + onb * (alpha - 1) * dd)
    D['ren.g'] = f(g[0])
    yh = R.stft.inverse(gh * Hr, gh * Hi, L)
    yn = R.nstft.inverse(g * Nr, g * Ni, L)
    D['ren.harm'], D['ren.noise_out'] = f(yh[0]), f(yn[0])
    y = R.render(m, F0b, N, s_dec, pulse, noise, creak)
    D['ren.out'] = f(y[0])
    assert torch.allclose(y, yh + yn, atol=1e-6)
    # the whole thing, as the public API runs it
    audio = tts.synth(ids, tags, row, speed, seed)
    D['audio'] = f(audio)
    print(name, 'phonemes', len(ids), 'frames', Tn, 'samples', L, 'max diff vs synth', float((audio - y[0]).abs().max()))
    save_file(D, os.path.join(out, f'{name}.safetensors'), metadata={'text': text, 'voice': voice})


for c in CASES:
    dump(*c)
