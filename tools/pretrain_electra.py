"""Continue ELECTRA's pretraining on technical text (domain-adaptive pretraining).

The parser's transformer was pretrained on general web text and fine-tuned on
the UD treebanks, which hold little technical writing.  Continuing the same
pretraining task (replaced-token detection) on FineWeb-Edu + Wikipedia teaches
it the vocabulary and phrasing first; the parser is then fine-tuned from it as
before (tools/train_parser_tf.py --model <out>).

    python tools/pretrain_electra.py --steps 40000            # GPU, resumable
    python tools/pretrain_electra.py --steps 50 --quick       # smoke test

Objective, as in the ELECTRA paper: a small generator fills in 15% masked word
pieces (MLM loss); the discriminator, the model the parser uses, marks each
piece as original or replaced (weight 50).  Text: data/raw/fineweb-edu/*-p*.jsonl
and data/raw/wikipedia/*.jsonl, documents packed into 128-piece windows.
The documents of data/bench/tech.jsonl are never trained on; they give the
held-out score printed at each checkpoint.
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "build", "electra-base-tech")
DISC = "google/electra-base-discriminator"
GEN = "google/electra-base-generator"
SOURCES = [os.path.join(ROOT, "data", "raw", "fineweb-edu", "fineweb-edu-p*.jsonl"),
           os.path.join(ROOT, "data", "raw", "wikipedia", "wikipedia-p*.jsonl")]
BENCH = os.path.join(ROOT, "data", "bench", "tech.jsonl")


def texts(files, skip):
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                t = json.loads(line)["text"]
                if t[:200] not in skip:
                    yield t


def windows(tok, docs, seq):
    """Pack documents into windows of seq pieces: [CLS] ... [SEP], split on document ends."""
    body = seq - 2
    buf = []
    for t in docs:
        buf += tok(t, add_special_tokens=False)["input_ids"] + [tok.sep_token_id]
        while len(buf) >= body:
            yield [tok.cls_token_id] + buf[:body] + [tok.sep_token_id]
            buf = buf[body:]


def batches(tok, files, skip, seq, bs, seed, skip_batches=0):
    """Endless batches; files reshuffled each pass, windows shuffled in a buffer."""
    rng = random.Random(seed)
    k = 0
    while True:
        fs = list(files)
        rng.shuffle(fs)
        pool = []
        for w in windows(tok, texts(fs, skip), seq):
            pool.append(w)
            if len(pool) >= bs * 64:
                rng.shuffle(pool)
                while len(pool) >= bs * 32:
                    b, pool = pool[:bs], pool[bs:]
                    k += 1
                    if k > skip_batches:
                        yield torch.tensor(b)


def mask(ids, tok, special, p=0.15):
    """BERT masking of 15% of pieces: 85% [MASK], the rest kept (ELECTRA's choice)."""
    sel = (torch.rand(ids.shape, device=ids.device) < p) & ~special
    inp = ids.clone()
    inp[sel & (torch.rand(ids.shape, device=ids.device) < 0.85)] = tok.mask_token_id
    return inp, sel


def step_loss(gen, disc, ids, tok):
    special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id) | (ids == tok.pad_token_id)
    inp, sel = mask(ids, tok, special)
    logits = gen(input_ids=inp).logits
    mlm = torch.nn.functional.cross_entropy(logits[sel].float(), ids[sel])
    with torch.no_grad():
        sample = torch.distributions.Categorical(logits=logits[sel].float()).sample()
    fake = ids.clone()
    fake[sel] = sample
    labels = (fake != ids).float()
    d = disc(input_ids=fake).logits.float()
    keep = ~special
    rtd = torch.nn.functional.binary_cross_entropy_with_logits(d[keep], labels[keep])
    acc = ((d[keep] > 0).float() == labels[keep]).float().mean()
    return mlm, rtd, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt-min", type=float, default=15.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    from transformers import AutoTokenizer, ElectraForMaskedLM, ElectraForPreTraining
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(DISC)
    tok.model_max_length = 10 ** 9      # documents are tokenized whole, then cut into windows
    gen = ElectraForMaskedLM.from_pretrained(GEN).to(dev)
    disc = ElectraForPreTraining.from_pretrained(DISC).to(dev)
    params = list(gen.parameters()) + list(disc.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * max(0.0, 1 - s / a.steps))
    ckpt = a.out + ".ckpt.pt"
    start = 0
    if a.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev)
        gen.load_state_dict(st["gen"]); disc.load_state_dict(st["disc"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["step"]
        print(f"resumed at step {start}", flush=True)

    with open(BENCH, encoding="utf-8") as f:
        bench = [json.loads(l)["text"] for l in f]
    skip = {t[:200] for t in bench}
    files = sorted(f for g in SOURCES for f in glob.glob(g))
    if a.quick:
        files = files[:2]
    print(f"{len(files)} text files; {a.steps} steps of {a.bs} x {a.seq} pieces; device {dev}", flush=True)
    held = list(windows(tok, bench, a.seq))[:512]

    def held_out():
        gen.eval(); disc.eval()
        state = torch.get_rng_state()
        torch.manual_seed(0)
        tot = [0.0, 0.0, 0.0]
        n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for i in range(0, len(held), a.bs):
                ids = torch.tensor(held[i:i + a.bs], device=dev)
                for j, v in enumerate(step_loss(gen, disc, ids, tok)):
                    tot[j] += float(v)
                n += 1
        torch.set_rng_state(state)
        gen.train(); disc.train()
        return [t / n for t in tot]

    def save(step, final=False):
        torch.save({"gen": gen.state_dict(), "disc": disc.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        if final:
            disc.electra.save_pretrained(a.out)
            tok.save_pretrained(a.out)

    if start == 0:
        m, r, acc = held_out()
        print(f"step 0  held-out tech: generator MLM {m:.3f}  RTD loss {r:.4f}  RTD acc {acc:.4f}", flush=True)
    gen.train(); disc.train()
    t0 = last = time.time()
    run = [0.0, 0.0, 0.0]
    step = start
    for ids in batches(tok, files, skip, a.seq, a.bs, a.seed + start, skip_batches=0):
        if step >= a.steps:
            break
        ids = ids.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            mlm, rtd, acc = step_loss(gen, disc, ids, tok)
        loss = mlm + 50.0 * rtd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        step += 1
        for j, v in enumerate((mlm, rtd, acc)):
            run[j] += float(v)
        if step % 500 == 0 or step == a.steps:
            k = 500 if step % 500 == 0 else step % 500
            rate = (step - start) / (time.time() - t0)
            print(f"step {step}  MLM {run[0]/k:.3f}  RTD {run[1]/k:.4f}  acc {run[2]/k:.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {rate:.2f} it/s  "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else 0:.1f} GB", flush=True)
            run = [0.0, 0.0, 0.0]
        if step % 5000 == 0:
            m, r, acc = held_out()
            print(f"step {step}  held-out tech: generator MLM {m:.3f}  RTD loss {r:.4f}  RTD acc {acc:.4f}", flush=True)
        if time.time() - last > a.ckpt_min * 60:
            save(step)
            last = time.time()
    m, r, acc = held_out()
    print(f"final  held-out tech: generator MLM {m:.3f}  RTD loss {r:.4f}  RTD acc {acc:.4f}", flush=True)
    save(step, final=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
