"""Plate reading accuracy on the AGH clips (ground truth: data/agh/gt.csv, one registration plate per clip).
Rule fixed before running: the clip's answer is the voted plate of the track with the most plate reads.
usage: python experiments/plate_eval.py outputs/gate_plates"""
import sys, csv, json, os

def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]

out = sys.argv[1] if len(sys.argv) > 1 else "outputs/gate_plates"
gt = {r["SRC"]: r["Vehicle_registration_plate"] for r in csv.DictReader(open("data/agh/gt.csv"), delimiter=";") if r["SRC"]}
rows = []; exact = 0; cerr = ctot = 0
for k, plate in gt.items():
    p = f"{out}/{k}.json"
    if not os.path.exists(p): continue
    d = json.load(open(p)); P = d.get("plates", {})
    best = max(P.values(), key=lambda v: v["reads"]) if P else {"plate": None, "reads": 0}
    pred = best["plate"] or ""; e = lev(pred, plate)
    exact += pred == plate; cerr += e; ctot += len(plate)
    rows.append((k, plate, pred, best["reads"], e))
    print("%-6s gt %-9s pred %-9s reads %3d  edits %d %s" % (k, plate, pred, best["reads"], e, "" if e == 0 else "<--"))
n = len(rows)
res = {"clips": n, "exact_plate": exact, "exact_rate": round(exact / n, 4), "char_error_rate": round(cerr / ctot, 4), "rows": rows}
print("exact %d/%d (%.1f%%), character error rate %.1f%%" % (exact, n, 100 * exact / n, 100 * cerr / ctot))
json.dump(res, open(f"{out}/plate_eval.json", "w"), indent=1)
