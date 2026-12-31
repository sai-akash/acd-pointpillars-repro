"""Sanity check: overfit a few frames (no augmentation); AP on those frames should rise toward 100."""
import json, sys, time, torch
sys.path.insert(0, __file__.rsplit('/tests', 1)[0])
from acd.config import Config
from acd.data import ConeDataset, collate
from acd.evaluate import evaluate
from acd.model import Detector
acd = len(sys.argv) > 1 and sys.argv[1] == 'acd'
cfg = Config(gt_sampling=False, flip_y=False, rot_range=(0, 0), scale_range=(1, 1), amp=False,
             pfn='attn' if acd else 'max', coord_attention=acd, diou_loss=acd)
ids = json.load(open('splits/split_reviewed.json'))['train'][::500][:2]
tr = ConeDataset(cfg, ids, True); te = ConeDataset(cfg, ids, False)
m = Detector(cfg, 0.5)
opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.0)
torch.manual_seed(0)
for it in range(int(sys.argv[2]) if len(sys.argv) > 2 else 120):
    m.train(); b = collate([tr[0], tr[1]])
    out = m(b); loss, p = m.loss(out, b['boxes']); opt.zero_grad(); loss.backward(); opt.step()
    if it % 25 == 0:
        m.train()  # BN batch stats: running stats (momentum 0.01) are not converged in a short overfit
        with torch.no_grad():
            preds = [m.predict(m(collate([te[i]])))[0] for i in range(2)]
        r = evaluate(preds, [torch.from_numpy(te[i]['boxes']) for i in range(2)], cfg)['all']
        print(it, f"loss {float(loss):.3f}", {k: round(v, 3) for k, v in p.items()}, f"AP_bev {r['AP_bev']:.1f} AP_3d {r['AP_3d']:.1f} ngt {r['n_gt']} ndet {sum(len(x[1]) for x in preds)}", flush=True)
