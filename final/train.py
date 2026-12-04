# Fine-tune Zero-DCE++ from the official Epoch99.pth on BDD100K night frames.
# Every arm uses the same init, data, schedule and seeds; only the extra loss term changes:
#   --variant none     L_zero-dce only                       (arm B, "standard Zero-DCE++ fine-tuned")
#   --variant sig      + lam * L_sig, emissive lamp pixels    (arm C, ours)
#   --variant sig_box  + lam * L_sig on the whole box         (mask ablation)
#   --variant angle    + lam * angular error on lamp pixels   (DeepUPE-style distance ablation)
#   --variant global   + lam * chroma L1 over every pixel     (global colour preservation, no labels)
import argparse, json, os, random, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from config import ZERO_DCE_PP, RUNS, SCALE, TRAIN_DIV
from zdce import ZeroDCEpp, zero_dce_loss, signal_loss, global_chroma_loss
from dataset import NightTrain


def run_name(variant, lam, seed, exp_target=0.6):
    if variant == 'none':
        # lower exposure targets = the brightness-matched control (does L_sig only help by brightening less?)
        return f'none_s{seed}' if exp_target == 0.6 else f'none_E{exp_target:g}_s{seed}'
    return f'{variant}_lam{lam:g}_s{seed}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='sig', choices=['none', 'sig', 'sig_box', 'angle', 'global'])
    ap.add_argument('--lam', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--tau', type=float, default=80)
    ap.add_argument('--exp_target', type=float, default=0.6, help='E in L_exp (official 0.6)')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    name = run_name(a.variant, a.lam, a.seed, a.exp_target)
    out = os.path.join(RUNS, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, 'final.pth')):
        print('already done', name)
        return

    net = ZeroDCEpp(SCALE // TRAIN_DIV)
    net.load_state_dict(torch.load(ZERO_DCE_PP, map_location='cpu'))
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)   # official optimiser settings

    mode = 'box' if a.variant == 'sig_box' else 'emissive'
    ds = NightTrain('train', mode=mode, tau=a.tau)
    g = torch.Generator().manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     drop_last=True, generator=g, persistent_workers=a.workers > 0)

    log = []
    step, t0, prev_secs = 0, time.time(), 0.0
    ck = os.path.join(out, 'ckpt.pth')
    if os.path.exists(ck):
        # the cloud container gets restarted now and then; carry on from the last checkpoint.
        # (the data order after a resume differs from an uninterrupted run, the schedule doesn't)
        st = torch.load(ck, map_location='cpu', weights_only=False)
        net.load_state_dict(st['net']); opt.load_state_dict(st['opt'])
        step, log, prev_secs = st['step'], st['log'], st['secs']
        torch.set_rng_state(st['rng']); g.manual_seed(a.seed + step)
        print(f'[{name}] resumed at step {step}', flush=True)
    while step < a.steps:
        for img, w in dl:
            enh, A = net(img)
            loss, parts = zero_dce_loss(img, enh, A, a.exp_target)
            extra = torch.zeros(())
            if a.variant in ('sig', 'sig_box'):
                extra = signal_loss(img, enh, w, 'l1')
            elif a.variant == 'angle':
                extra = signal_loss(img, enh, w, 'angle')
            elif a.variant == 'global':
                extra = global_chroma_loss(img, enh)
            # L_sig is still logged for 'none' so we can see how far the baseline drifts
            with torch.no_grad():
                sig_l1 = signal_loss(img, enh, w, 'l1').item()
            total = loss + a.lam * extra if a.variant != 'none' else loss
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            opt.step()
            step += 1
            rec = dict(step=step, total=total.item(), extra=extra.item(), sig_l1=sig_l1,
                       **{k: v.item() for k, v in parts.items()})
            log.append(rec)
            if step % 25 == 0 or step == 1:
                print(f"[{name}] step {step}/{a.steps} total {rec['total']:.4f} exp {rec['exp']:.4f} "
                      f"col {rec['col']:.4f} sig_l1 {sig_l1:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if step % 100 == 0 and step < a.steps:
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, log=log,
                                secs=prev_secs + time.time() - t0, rng=torch.get_rng_state()), ck + '.tmp')
                os.replace(ck + '.tmp', ck)
            if step >= a.steps:
                break

    torch.save(net.state_dict(), os.path.join(out, 'final.pth'))
    json.dump(dict(args=vars(a), log=log, seconds=prev_secs + time.time() - t0), open(os.path.join(out, 'train_log.json'), 'w'))
    if os.path.exists(ck):
        os.remove(ck)
    print('saved', out)


if __name__ == '__main__':
    main()
