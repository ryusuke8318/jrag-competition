# 読み手・リランカーのスープ
import hashlib, os, shutil, sys, torch
from safetensors.torch import load_file, save_file
name, specs = sys.argv[1], [(s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in sys.argv[2:]]
ms = [load_file(p + "/model.safetensors") for p, _ in specs]
a = ms[0]
assert all(m.keys() == a.keys() and all(m[k].shape == a[k].shape for k in a) for m in ms)
out = {k: sum(w * m[k].float() for m, (_, w) in zip(ms, specs)).to(a[k].dtype).contiguous() for k in a}
R = specs[0][0]; tmp = "/root/soup_tmp"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
save_file(out, tmp + "/model.safetensors", metadata={"format": "pt"})
for f in os.listdir(R):
    if f not in ("model.safetensors", ".gitattributes", "README.md"):
        shutil.copy(os.path.realpath(R + "/" + f), tmp + "/" + f)
open(tmp + "/README.md", "w").write(" + ".join(f"{w} x {p.rstrip(chr(47)).split(chr(47))[-1]}" for p, w in specs) + " (linear weight average in float32)\n")
h = hashlib.sha1(open(tmp + "/model.safetensors", "rb").read()).hexdigest()
d = f"/root/hub/models--ryusuke8318--{name}/snapshots/{h}"
os.makedirs(os.path.dirname(d), exist_ok=True); shutil.move(tmp, d)
os.makedirs(f"/root/hub/models--ryusuke8318--{name}/refs", exist_ok=True); open(f"/root/hub/models--ryusuke8318--{name}/refs/main", "w").write(h)
print("SOUP", name, h)
