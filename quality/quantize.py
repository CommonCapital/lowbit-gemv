"""Weight quantizers for the lowbit format, in PyTorch.

Format (same as include/lowbit.cuh): groups of 64 weights along each row, codes
q in [0, 2^bits - 1], w ~= s*q + m with s and m stored as fp16.
"""
import torch

GROUP = 64


def _codes(g, s, m, levels):
    return torch.round((g - m) / s).clamp_(0, levels)


def _to_fp16(s, m):
    """Round scale/offset to what the format stores. Unusable scales become 1."""
    s = s.half().float()
    m = m.half().float()
    return torch.where((s > 0) & torch.isfinite(s), s, torch.ones_like(s)), m


def _minmax_params(g, levels):
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    s = (mx - mn) / levels
    return _to_fp16(torch.where(s > 0, s, torch.ones_like(s)), mn)


def quantize_minmax(w, bits):
    """Same result as pack_weights() in lowbit.cuh. Returns dequantized weights."""
    levels = 2 ** bits - 1
    g = w.float().reshape(-1, GROUP)
    s, m = _minmax_params(g, levels)
    return (_codes(g, s, m, levels) * s + m).reshape(w.shape)


def fit_mse(g, bits, weight=None, shrinks=(0.0, 0.1, 0.2, 0.3), refits=3):
    """Find (s, m) per group (last dim of g) that minimize the weighted squared error.

    Starts from several clipped ranges, alternates rounding with a least-squares
    fit of (s, m), and keeps the best result. Min-max is one of the candidates,
    so the error of a group is never higher than with min-max.
    weight: optional importance of each position, broadcastable to g.
    """
    levels = 2 ** bits - 1
    wt = torch.ones_like(g[:1]) if weight is None else weight.float()
    wt = wt / wt.sum(-1, keepdim=True)
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    gmean = (wt * g).sum(-1, keepdim=True)

    best_s, best_m = _minmax_params(g, levels)
    best_e = (wt * (_codes(g, best_s, best_m, levels) * best_s + best_m - g) ** 2).sum(-1, keepdim=True)

    for lo in shrinks:
        for hi in shrinks:
            a = mn + lo * (gmean - mn)
            b = mx + hi * (gmean - mx)
            s, m = _to_fp16((b - a) / levels, a)
            for it in range(refits + 1):
                q = _codes(g, s, m, levels)
                e = (wt * (q * s + m - g) ** 2).sum(-1, keepdim=True)
                better = e < best_e
                best_e = torch.where(better, e, best_e)
                best_s = torch.where(better, s, best_s)
                best_m = torch.where(better, m, best_m)
                if it == refits:
                    break
                qmean = (wt * q).sum(-1, keepdim=True)
                var = (wt * (q - qmean) ** 2).sum(-1, keepdim=True)
                cov = (wt * (q - qmean) * (g - gmean)).sum(-1, keepdim=True)
                ns = torch.where(var > 0, cov / var.clamp_min(1e-12), s)
                s, m = _to_fp16(ns, gmean - ns * qmean)
    return best_s, best_m


def quantize_mse(w, bits):
    """Minimize the squared error of every group. Returns dequantized weights."""
    g = w.float().reshape(-1, GROUP)
    s, m = fit_mse(g, bits)
    return (_codes(g, s, m, 2 ** bits - 1) * s + m).reshape(w.shape)


def quantize_gptq(w, hessian, bits, damp=0.01):
    """GPTQ (Frantar et al., 2022) writing into the same format.

    Quantizes columns left to right and moves each column's rounding error onto
    the columns that are not quantized yet, using hessian = sum of x x^T over
    calibration inputs. (s, m) of a group are fitted when the group is reached,
    weighted by how much each column's error costs.
    """
    levels = 2 ** bits - 1
    w = w.float().clone()
    N, K = w.shape
    h = hessian.float().clone()
    diag = torch.arange(K, device=h.device)
    dead = h[diag, diag] == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0
    mean = h[diag, diag].mean()
    for attempt in range(5):
        h[diag, diag] += damp * mean * (10 ** attempt)
        chol, info = torch.linalg.cholesky_ex(h)
        if info == 0:
            hinv = torch.cholesky_inverse(chol)
            del chol
            u, info = torch.linalg.cholesky_ex(hinv, upper=True)
            del hinv
            if info == 0:
                break
    else:
        raise RuntimeError("hessian is not positive definite")
    del h

    out = torch.empty_like(w)
    for a in range(0, K, GROUP):
        b = a + GROUP
        ub = u[a:b, a:b]
        d = ub.diagonal()
        cur = w[:, a:b].clone()
        s, m = fit_mse(cur, bits, weight=(1.0 / d ** 2)[None])
        err = torch.empty_like(cur)
        for i in range(GROUP):
            c = cur[:, i:i + 1]
            q = _codes(c, s, m, levels) * s + m
            out[:, a + i:a + i + 1] = q
            e = (c - q) / d[i]
            err[:, i:i + 1] = e
            if i + 1 < GROUP:
                cur[:, i + 1:] -= e * ub[i, i + 1:]
        if b < K:
            w[:, b:] -= err @ u[a:b, b:]
    return out


QUANTIZERS = {"minmax": quantize_minmax, "mse": quantize_mse}
