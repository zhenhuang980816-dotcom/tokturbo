# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Receivers of the paper and the EXIT measurement of the priors.

Every image is one IRA LDPC codeword: n tokens of b = 14 bits (K = 14 n information bits), rate 1/2 or 2/3 by
puncturing the parity, QPSK or 16QAM over AWGN or Rayleigh fast fading. Priors over the same VQ-16 tokens:
  ar  LlamaGen raster prior, whose context is the current decision on every earlier position;
  ra  RandAR any-order prior and
  mg  Halton-MaskGIT masked prior, whose reliable colored context (RCC) holds the reliable tokens (largest posterior
      probability >= tau) of the other three classes of a 2 x 2 pattern, so that no token enters its own prediction.
Every call of a prior is the soft-in soft-out prior (SSP): token likelihoods from the bit LLRs, fusion with the
prediction of the prior and the extrinsic LLR of every bit.
Receivers (keys of the result files):
  separate    BP only;
  oneshot_p   one-shot fusion of the BP output with the prior, never fed back to BP;
  turbo_p     TokTurbo, the closed loop of Algorithm 1 with turbo iterative scheduling (TIS): the scaled and clipped
              extrinsic LLRs of the prior return to BP as a priori LLRs, and the loop stops when all parity checks are
              satisfied or after `outer` calls of the prior;
  genie_p     one-shot fusion with the true tokens as context (all earlier tokens for ar, all tokens of the other
              classes for ra and mg), i.e. the variant without feedback and with the true context;
  iter_p      token-domain iteration: the BP posterior is fused with the prior again and again, with the reliable
              tokens of the last fusion as context, never fed back to BP (as many prior calls as turbo_p);
  fill_p      gating and completion: tokens whose BP posterior is below tau are erased and completed by the prior;
  crc_p       CRC erasure and completion: blocks of 8 tokens (raster order) with a wrong decision are erased (an ideal
              CRC without overhead) and completed by the prior;
  seplong     BP only with the iteration budget of TokTurbo, bp_first + (outer - 1) bp_iters iterations.
Every receiver keeps the BP codeword when its syndrome is zero.
"""
import math
import time

import numpy as np
import torch

from . import anyorder, channel, masked, raster

NB = 14
SEED = 20261011


def token_bits(tokens):
    sh = torch.arange(NB - 1, -1, -1, device=tokens.device)
    return ((tokens[..., None] >> sh) & 1).reshape(tokens.shape[0], -1)


def bits_to_tokens(bits):
    w = (2 ** torch.arange(NB - 1, -1, -1, device=bits.device)).view(1, 1, NB)
    return (bits.view(bits.shape[0], -1, NB) * w).sum(-1)


class Prior:
    """Soft-in soft-out decoder made of a token prior: token likelihoods from bit LLRs, the log prior given the
    context and the fusion that returns extrinsic bit LLRs. kind 'ar' uses LlamaGen with teacher forcing on the
    given tokens, kinds 'ra' and 'mg' see only the reliable tokens of their context."""

    def __init__(self, kind, model, alpha=1.0, ctx="colored"):
        self.kind, self.model, self.alpha, self.ctx = kind, model, alpha, ctx
        dev = next(model.parameters()).device
        v = torch.arange(raster.V, device=dev)
        b = (v[:, None] >> torch.arange(NB - 1, -1, -1, device=dev)) & 1
        self.pm = (1 - 2 * b).float()
        self.zero = b == 0

    def token_ll(self, Lb):
        """Log-likelihood of every token index (up to a constant) from the bit LLRs of its b bits."""
        return 0.5 * Lb @ self.pm.T

    def logq(self, tokens, reliable, cls):
        """Log prior of every token given the context. ctx 'colored': reliable tokens of the other three classes
        (four passes); 'single': all reliable tokens in one pass, so that a reliable token sees itself; 'loo': exact
        leave-one-out, one pass per position (masked prior only)."""
        if self.kind == "ar":
            logits = raster.teacher_logits(self.model, tokens, cls)
        elif self.kind == "mg":
            if self.ctx == "single":
                logits = masked.masked_logits(self.model, tokens, reliable, cls)
            elif self.ctx == "loo":
                logits = masked.loo_logits(self.model, tokens, reliable, cls)
            else:
                logits = masked.colored_logits(self.model, tokens, reliable, cls)
        else:
            if self.ctx == "single":
                pos = torch.arange(tokens.shape[1], device=tokens.device)
                logits = anyorder.query_logits(self.model, tokens, reliable, cls, pos, pos)
            else:
                logits = anyorder.colored_logits(self.model, tokens, reliable, cls)
        return torch.log_softmax(logits, -1)

    @torch.no_grad()
    def fuse(self, Lb, logq):
        """Token posterior, its decisions and the extrinsic bit LLRs (posterior bit LLRs minus the input LLRs)."""
        post = self.token_ll(Lb) + self.alpha * logq
        app = torch.stack([post.masked_fill(~self.zero[:, j], float("-inf")).logsumexp(-1)
                           - post.masked_fill(self.zero[:, j], float("-inf")).logsumexp(-1) for j in range(NB)], -1)
        return post, post.argmax(-1), app - Lb


def context(post, tau):
    """Decisions and reliability flags from a log-domain token posterior."""
    p = torch.softmax(post, -1)
    conf, tok = p.max(-1)
    return tok, conf >= tau


class Clock:
    """Accumulated CUDA-synchronized wall time per receiver."""

    def __init__(self):
        self.t = {}

    def __call__(self, key, t0):
        torch.cuda.synchronize()
        self.t[key] = self.t.get(key, 0.0) + time.time() - t0
        return time.time()


def now():
    torch.cuda.synchronize()
    return time.time()


@torch.no_grad()
def decode_batch(code, priors, tok, cls, snr_db, gen, a, clock=None):
    """Send a batch of token images over the channel and decode it with every receiver.

    a: options (see scripts/run_receivers.py) with rate, mod, fading, bp_first, bp_iters, outer, gamma, clip, tau,
    genie, extra, fill_priors, fill_rounds, trace_mi and trace_rel. Returns the decisions of every receiver, the TER
    after every call of the prior in the closed loop, the call at which every codeword satisfied all parity checks
    (outer if never) and the optional traces. The clock collects the time of every receiver as increments: separate
    is the first BP, oneshot_p, fill_p, crc_p and seplong add to separate, and iter_p and turbo_p add to
    separate + oneshot_p."""
    B, K, n = tok.shape[0], code.K, tok.shape[1]
    clock = clock or Clock()
    extra = set(filter(None, a.extra.split(",")))
    mask = channel.tx_mask(code.K, code.M, a.rate, tok.device)
    Lch, _ = channel.channel_llrs(code.encode(token_bits(tok)), mask, a.mod, snr_db, gen, a.fading)
    t0 = now()
    app0 = code.decode(Lch, a.bp_first)
    hard0 = (app0 < 0).long()
    w0 = code.syndrome_weight(hard0)
    valid0 = w0 == 0
    Lb0 = app0[:, :K].view(B, n, NB)
    sep = bits_to_tokens(hard0[:, :K])
    t0 = clock("separate", t0)
    res, traj, rounds, info = {"separate": sep}, {}, {}, {}
    if "seplong" in extra:
        app = code.decode(Lch, a.bp_first + (a.outer - 1) * a.bp_iters)
        res["seplong"] = bits_to_tokens((app[:, :K] < 0).long())
        t0 = clock("seplong", t0)
    for name, pr in priors.items():
        ctx_t, rel = context(pr.token_ll(Lb0), a.tau)
        post, d1, E1 = pr.fuse(Lb0, pr.logq(ctx_t, rel, cls))
        res[f"oneshot_{name}"] = torch.where(valid0[:, None], sep, d1)
        t0 = clock(f"oneshot_{name}", t0)
        if a.genie:
            _, d_g, _ = pr.fuse(Lb0, pr.logq(tok, torch.ones_like(rel), cls))
            res[f"genie_{name}"] = d_g
            t0 = now()
        if "iter" in extra:
            ll, p_i, last = pr.token_ll(Lb0), post, None
            for _ in range(1, a.outer):
                c_i, r_i = context(p_i, a.tau)
                if last is not None and torch.equal(c_i, last[0]) and torch.equal(r_i, last[1]):
                    break  # same context, same fusion: converged
                p_i, last = ll + pr.alpha * pr.logq(c_i, r_i, cls), (c_i, r_i)
            res[f"iter_{name}"] = torch.where(valid0[:, None], sep, p_i.argmax(-1))
            t0 = clock(f"iter_{name}", t0)
        complete = {"ra": anyorder.complete, "mg": masked.complete}.get(name) \
            if name in a.fill_priors.split(",") else None
        if complete is not None and "fill" in extra:
            c_f, r_f = context(pr.token_ll(Lb0), a.tau)
            filled = complete(pr.model, c_f, r_f, cls, a.fill_rounds)
            res[f"fill_{name}"] = torch.where(valid0[:, None], sep, filled)
            t0 = clock(f"fill_{name}", t0)
        if complete is not None and "crc" in extra:
            ok = (sep == tok).view(B, -1, 8).all(-1).repeat_interleave(8, dim=1)
            filled = complete(pr.model, sep, ok, cls, a.fill_rounds)
            res[f"crc_{name}"] = torch.where(valid0[:, None], sep, filled)
            t0 = clock(f"crc_{name}", t0)
        t0 = now()
        # TokTurbo: the first call above, then BP with the prior's message and the next call, until the syndrome is 0
        dec = res[f"oneshot_{name}"]
        A = (a.gamma * E1).clamp(-a.clip, a.clip).reshape(B, K)
        ctx_t, rel = context(post, a.tau)
        ctx_t = torch.where(valid0[:, None], sep, ctx_t)
        rel = rel | valid0[:, None]
        w = w0
        done = torch.where(valid0, 0, a.outer)
        ter = [(dec != tok).float().mean().item()]
        tr = {}
        if a.trace_mi:  # measured trajectory: MI of the message into the prior and of the message back to the code
            u_bits = token_bits(tok)
            tr["mi_in"], tr["mi_out"] = [mi_hist(Lb0.reshape(B, K), u_bits)], [mi_hist(A, u_bits)]
            tr["first_call"] = first_call_stats(pr, Lb0, tok, u_bits)
        if a.trace_rel:
            tr["rel"], tr["dec"] = [rel[:a.trace_rel].cpu().numpy()], [dec[:a.trace_rel].cpu().numpy()]
        for r in range(1, a.outer):
            if bool((w == 0).all()):
                break
            app = code.decode(Lch + torch.cat([A, torch.zeros_like(A)], 1), a.bp_iters)
            hard = (app < 0).long()
            w = code.syndrome_weight(hard)
            Ed = (app[:, :K] - A).view(B, n, NB)
            post, dec, E = pr.fuse(Ed, pr.logq(ctx_t, rel, cls))
            valid = w == 0
            done = torch.where(valid & (done == a.outer), r, done)
            cw = bits_to_tokens(hard[:, :K])
            dec = torch.where(valid[:, None], cw, dec)
            A = (a.gamma * E).clamp(-a.clip, a.clip).reshape(B, K)
            ctx_t, rel = context(post, a.tau)
            ctx_t = torch.where(valid[:, None], cw, ctx_t)
            rel = rel | valid[:, None]
            ter.append((dec != tok).float().mean().item())
            if a.trace_mi:
                tr["mi_in"].append(mi_hist(Ed.reshape(B, K), u_bits))
                tr["mi_out"].append(mi_hist(A, u_bits))
            if a.trace_rel:
                tr["rel"].append(rel[:a.trace_rel].cpu().numpy())
                tr["dec"].append(dec[:a.trace_rel].cpu().numpy())
        traj[name] = ter + [ter[-1]] * (a.outer - len(ter))
        for k in ("mi_in", "mi_out"):
            if k in tr:
                tr[k] = tr[k] + [tr[k][-1]] * (a.outer - len(tr[k]))
        info[name] = tr
        rounds[name] = done.cpu().numpy()
        res[f"turbo_{name}"] = dec
        t0 = clock(f"turbo_{name}", t0)
    return res, traj, rounds, info


def first_call_stats(pr, Lb0, tok, u_bits, taus=(0.3, 0.5, 0.7, 0.9)):
    """Per image, for the first call of the prior on the real BP output: mutual information of the information-bit
    LLRs (histogram estimate with 41 bins and time average) and the reliable and the reliable-and-wrong fractions of
    the likelihood context, i.e. the setting of Proposition 1 without the Gaussian model."""
    B = tok.shape[0]
    L = Lb0.reshape(B, -1)
    ll = pr.token_ll(Lb0)
    out = {"mi_hist": [mi_hist(L[i], u_bits[i], bins=41) for i in range(B)],
           "mi_avg": [mi_from_llr(L[i], u_bits[i]) for i in range(B)]}
    for t in taus:
        c, r = context(ll, t)
        out[f"rel_{t:g}"] = r.float().mean(1).tolist()
        out[f"wrong_{t:g}"] = (r & (c != tok)).float().mean(1).tolist()
    return out


def J(sigma):
    """Mutual information of a consistent Gaussian LLR with standard deviation sigma (trapezoidal rule)."""
    if sigma < 1e-6:
        return 0.0
    x = np.linspace(-40, 40, 20001)
    mu = sigma ** 2 / 2
    p = np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / np.sqrt(2 * np.pi * sigma ** 2)
    return float(1 - np.trapezoid(p * np.log2(1 + np.exp(-x)), x))


def sigma_for(ia):
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if J(mid) < ia else (lo, mid)
    return (lo + hi) / 2


def mi_from_llr(L, b):
    """Time-average estimate 1 - E[log2(1 + exp(-(1 - 2b) L))], exact only for consistent LLRs."""
    s = (1 - 2 * b).float() * L.float()
    return float(1 - (torch.nn.functional.softplus(-s) / math.log(2)).mean())


def mi_hist(L, b, lim=40.0, bins=321):
    """Histogram estimate of I(B; L) in bits, nonnegative and valid for inconsistent (miscalibrated) LLRs."""
    L = L.float().clamp(-lim, lim).flatten()
    b = b.flatten().bool()
    h0 = torch.histc(L[~b], bins=bins, min=-lim, max=lim)
    h1 = torch.histc(L[b], bins=bins, min=-lim, max=lim)
    n0, n1 = h0.sum(), h1.sum()
    if n0 == 0 or n1 == 0:
        return 0.0
    p0, p1 = h0 / n0, h1 / n1
    w0, w1 = n0 / (n0 + n1), n1 / (n0 + n1)
    pl = w0 * p0 + w1 * p1
    t0 = torch.where(p0 > 0, p0 * torch.log2(p0 / pl.clamp_min(1e-30)), torch.zeros_like(p0)).sum()
    t1 = torch.where(p1 > 0, p1 * torch.log2(p1 / pl.clamp_min(1e-30)), torch.zeros_like(p1)).sum()
    return float(w0 * t0 + w1 * t1)


def apriori(b, ia, gen):
    """Consistent Gaussian a priori LLRs with mutual information ia for the bits b."""
    s = sigma_for(ia)
    return s ** 2 / 2 * (1 - 2 * b).float() + s * torch.randn(b.shape, generator=gen, device=b.device)


@torch.no_grad()
def measure_exit(priors, code, tokens, classes, a):
    """EXIT functions measured as the receiver uses the modules (Section IV-A).

    Prior: Gaussian a priori LLRs of mutual information I_A on every bit. The context comes either from the
    likelihood alone ('lik', the first call of the receiver) or from the posterior fused with the prior once
    ('fused', the later calls, which take their decisions from the posterior). The output is the message that the
    code receives, clip(gamma E), and I_E is measured with the histogram estimator (valid for miscalibrated LLRs) and,
    for reference, with the time average. 'true' uses the true tokens, 'free' an empty context (the per-position
    marginal of the prior) and 'frac<f>' a random fraction f of the true tokens.
    Code: a priori LLRs of I_A on the information bits, I_E of its extrinsic LLRs after bp_iters iterations, BPSK per
    real dimension (QPSK) over AWGN.
    a: options with ias, taus, fracs, gamma, clip, tau, batch, snrs and bp_iters."""
    dev = str(code.var.device)
    ias = [float(x) for x in a.ias.split(",")]
    taus = [float(x) for x in a.taus.split(",")]
    fracs = [float(x) for x in a.fracs.split(",")] if a.fracs else []
    res = {"ias": ias, "taus": taus, "fracs": fracs, "gamma": a.gamma, "clip": a.clip, "n": len(tokens), "prior": {},
           "prior_timeavg": {}, "rel_stats": {}, "ldpc": {}}
    for name, pr in priors.items():
        keys = ["true"] + ([f"lik_tau{t:g}" for t in taus] + [f"fused_tau{t:g}" for t in taus] + ["free"]
                           + [f"frac{f:g}" for f in fracs] if name in ("ra", "mg") else ["lik", "fused"])
        curves = {k: [] for k in keys}
        curves_ta = {k: [] for k in keys}
        stats = {f"{c}_tau{t:g}": {"rel": [], "wrong": []} for c in ("lik", "fused") for t in taus}
        for ia in ias:
            acc = {k: [0.0, 0.0] for k in keys}
            sacc = {k: [0.0, 0.0] for k in stats}
            for i in range(0, len(tokens), a.batch):
                gen = torch.Generator(device=dev)
                gen.manual_seed(SEED + i + int(1000 * ia))
                tok = torch.as_tensor(tokens[i:i + a.batch], device=dev, dtype=torch.long)
                cl = classes[i:i + a.batch]
                b = token_bits(tok).view(tok.shape[0], -1, NB)
                La = apriori(b, ia, gen) if ia > 0 else torch.zeros(b.shape, device=dev)
                ll = pr.token_ll(La)
                every = torch.ones_like(tok, dtype=torch.bool)
                gf = torch.Generator(device=dev)
                gf.manual_seed(SEED + 13 * i)  # the same visible subset at every I_A
                vis_u = torch.rand(tok.shape, generator=gf, device=dev)
                for k in keys:
                    if k == "true":
                        lq = pr.logq(tok, every, cl)
                    elif k == "free":
                        lq = pr.logq(tok, torch.zeros_like(every), cl)
                    elif k.startswith("frac"):
                        lq = pr.logq(tok, vis_u < float(k[4:]), cl)
                    else:
                        t = float(k.split("tau")[1]) if "tau" in k else a.tau
                        ctx_t, rel = context(ll, t)
                        if k.startswith("lik") and k in stats:
                            sacc[k][0] += rel.float().mean().item() * tok.shape[0]
                            sacc[k][1] += (rel & (ctx_t != tok)).float().mean().item() * tok.shape[0]
                        if k.startswith("fused"):
                            ctx_t, rel = context(ll + pr.alpha * pr.logq(ctx_t, rel, cl), t)
                            if k in stats:
                                sacc[k][0] += rel.float().mean().item() * tok.shape[0]
                                sacc[k][1] += (rel & (ctx_t != tok)).float().mean().item() * tok.shape[0]
                        lq = pr.logq(ctx_t, rel, cl)
                    E = pr.fuse(La, lq)[2]
                    msg = (a.gamma * E).clamp(-a.clip, a.clip)
                    acc[k][0] += mi_hist(msg, b) * tok.shape[0]
                    acc[k][1] += mi_from_llr(E, b) * tok.shape[0]
            for k in keys:
                curves[k].append(acc[k][0] / len(tokens))
                curves_ta[k].append(acc[k][1] / len(tokens))
            for k in stats:
                stats[k]["rel"].append(sacc[k][0] / len(tokens))
                stats[k]["wrong"].append(sacc[k][1] / len(tokens))
            print(name, f"I_A {ia:.3f}", {k: round(v[-1], 4) for k, v in curves.items()}, flush=True)
        res["prior"][name] = curves
        res["prior_timeavg"][name] = curves_ta
        if name in ("ra", "mg"):
            res["rel_stats"][name] = stats
    for snr in [float(s) for s in a.snrs.split(",")]:
        res["ldpc"][f"{snr:g}"] = code_exit(code, tokens, ias, snr, a.bp_iters, a.batch)
        print("LDPC", f"Es/N0 {snr:+.2f}", [round(v, 3) for v in res["ldpc"][f"{snr:g}"]], flush=True)
    return res


@torch.no_grad()
def code_exit(code, tokens, ias, snr, bp_iters, batch):
    """EXIT function of the code at one Es/N0: I_E of the extrinsic LLRs of the information bits after bp_iters
    iterations for Gaussian a priori LLRs of mutual information I_A, BPSK per real dimension over AWGN."""
    dev = str(code.var.device)
    sigma2 = 10 ** (-snr / 10)
    curve = []
    for ia in ias:
        acc = 0.0
        for i in range(0, len(tokens), batch):
            gen = torch.Generator(device=dev)
            gen.manual_seed(SEED + 7 * i + int(1000 * ia) + int(100 * snr))
            tok = torch.as_tensor(tokens[i:i + batch], device=dev, dtype=torch.long)
            u = token_bits(tok)
            x = 1.0 - 2.0 * code.encode(u).float()
            Lch = 2 * (x + torch.randn(x.shape, generator=gen, device=dev) * sigma2 ** 0.5) / sigma2
            A = apriori(u, ia, gen) if ia > 0 else torch.zeros(u.shape, device=dev)
            app = code.decode(Lch + torch.cat([A, torch.zeros_like(A)], 1), bp_iters)
            acc += mi_hist(app[:, :code.K] - A, u) * tok.shape[0]
        curve.append(acc / len(tokens))
    return curve
