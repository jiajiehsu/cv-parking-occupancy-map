"""Build team_pack/ : everything a teammate needs to run the project without the 4.9 GB PKLot download or a GPU.
  data/pklot/PUCPR_<day>/{images/*.jpg, frames.txt (relative paths), gt.json}   3 evaluation days
  data/videos/p5587732.mp4                                                       top-down demo video
  outputs/{pklot_pucpr,p5587732}/{camera.mp4,timeline.json,summary.json}         for  web/app.py --replay
Then zip it as team_pack.zip (code comes from GitHub)."""
import os, shutil, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "team_pack")
shutil.rmtree(P, ignore_errors=True)
n = 0
for day in ("2012-10-29", "2012-10-11", "2012-11-08"):
    src = os.path.join(ROOT, "data", "pklot", "PUCPR_" + day); dst = os.path.join(P, "data", "pklot", "PUCPR_" + day)
    os.makedirs(os.path.join(dst, "images"))
    rel = []
    for line in open(os.path.join(src, "frames.txt"), encoding="utf-8"):
        f = line.strip()
        if not f: continue
        shutil.copy2(f, os.path.join(dst, "images", os.path.basename(f))); n += 1
        rel.append("data/pklot/PUCPR_%s/images/%s" % (day, os.path.basename(f)))
    open(os.path.join(dst, "frames.txt"), "w", encoding="utf-8").write("\n".join(rel) + "\n")
    shutil.copy2(os.path.join(src, "gt.json"), dst)
os.makedirs(os.path.join(P, "data", "videos"))
shutil.copy2(os.path.join(ROOT, "data", "videos", "p5587732.mp4"), os.path.join(P, "data", "videos"))
for scene in ("pklot_pucpr", "p5587732"):
    d = os.path.join(P, "outputs", scene); os.makedirs(d)
    for f in ("camera.mp4", "timeline.json", "summary.json"):
        shutil.copy2(os.path.join(ROOT, "outputs", scene, f), d)
shutil.copy2(os.path.join(ROOT, "docs", "TEAM_GUIDE_zh.md"), os.path.join(P, "README_組員必讀.md"))
print("images", n)
shutil.make_archive(os.path.join(ROOT, "team_pack"), "zip", P)
print("zip MB", round(os.path.getsize(os.path.join(ROOT, "team_pack.zip")) / 1e6, 1))
