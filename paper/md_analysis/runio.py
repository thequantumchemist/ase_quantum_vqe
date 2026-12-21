"""Load an MD run written by h2_md.py: <name>.json in the working directory, or the archived
compressed copy ../data/md/<name>.npz shipped with the repository."""
import json, os
import numpy as np

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "md")


def load_run(name):
    if os.path.exists(name + ".json"):
        return json.load(open(name + ".json"))
    z = np.load(os.path.join(_DATA, name + ".npz"), allow_pickle=False)
    d = {k: z[k].tolist() for k in z.files if k != "meta"}
    d.update(json.loads(str(z["meta"])))
    return d


def h3p_files(prefix):
    """Files h3p_<prefix>_s<seed>.npz written by h3p_md.py, sorted by seed: those in the working
    directory if present, otherwise the archived copies in ../data/md/h3p/."""
    import glob
    files = glob.glob(f"h3p_{prefix}_s*.npz") or glob.glob(os.path.join(_DATA, "h3p", f"h3p_{prefix}_s*.npz"))
    return sorted(files, key=lambda f: int(f.rsplit("_s", 1)[-1][:-4]))
