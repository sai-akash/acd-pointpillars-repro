"""Oracle test: feed perfect head outputs built from the targets through
predict() + evaluate(). Checks assign/encode/decode/direction/NMS/AP code: expect AP ~100."""
import json, math, sys, torch
sys.path.insert(0, __file__.rsplit('/tests', 1)[0])
from acd.config import Config
from acd.data import ConeDataset, collate
from acd.evaluate import evaluate
from acd.model import Detector, encode
cfg = Config()
ids = json.load(open('splits/split_reviewed.json'))['test'][::40]
ds = ConeDataset(cfg, ids, False)
m = Detector(cfg, 0.5)
preds, gts = [], []
for i in range(len(ds)):
    g = torch.from_numpy(ds[i]['boxes'])
    lab, ign, mt = m.assign(g)
    pos = lab > 0
    cls = torch.full((1, m.anchors.shape[0]), -10.0)
    box = torch.zeros(1, m.anchors.shape[0], 7)
    dr = torch.zeros(1, m.anchors.shape[0], 2)
    if pos.any():
        # one exact anchor per GT scores highest; others slightly lower
        cls[0, pos] = 2.0
        t = encode(g[mt[pos]], m.anchors[pos])
        box[0, pos] = t
        rot = (g[mt[pos], 6] - cfg.dir_offset) % (2 * math.pi)
        d = (rot // math.pi).long().clamp(0, 1)
        dr[0, pos, d] = 5.0
    preds += m.predict((cls, box, dr)); gts.append(g)
r = evaluate(preds, gts, cfg)
print(json.dumps(r, indent=1))
assert r['all']['AP_bev'] > 95 and r['all']['AP_3d'] > 95, 'pipeline broken'
print('OK')
