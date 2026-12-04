import cv2, sys, json, time
sys.path.insert(0, 'src')
from detector import Sam3Detector
fr = open('data/pklot/PUCPR_2012-10-29/frames.txt').read().split('\n')
gt = json.load(open('data/pklot/PUCPR_2012-10-29/gt.json'))
idx = (20, 80, 120)
print('gt occupied', [sum(gt[str(i)].values()) for i in idx])
d = Sam3Detector('car', threshold=0.4)
import torch
for i in idx:
    im = cv2.imread(fr[i]); t = time.time(); b = d.detect(im); torch.cuda.synchronize()
    print(i, 'boxes', len(b), '%.0f ms' % (1000 * (time.time() - t)))
print('peak VRAM GB %.2f' % (torch.cuda.max_memory_allocated() / 1e9))
im = cv2.imread(fr[80]); b = d.detect(im)
for x1, y1, x2, y2, s in b: cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
cv2.imwrite('outputs/inspect/sam3_pucpr80.jpg', im)
