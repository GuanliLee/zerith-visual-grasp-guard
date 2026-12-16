"""Export full 50-step futures from qualifying original-24 simulation recordings.

Usage: python extract_native.py --root COPIED_PILOT_TREE --out NEW_DATASET_DIR
Each selected qualification.json must be bound to the adjacent trajectory.h5.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_windows import sha256

VIEWS = ("head_view_cam","left_wrist_cam","right_wrist_cam")


def extract(receipt_path, dest):
    r = json.loads(receipt_path.read_text(encoding="utf8"))
    if r.get("qualified") is not True:
        return []
    h5 = receipt_path.parent / "trajectory.h5"
    if sha256(h5) != r["trajectory_sha256"]:
        raise ValueError(f"Physical qualification not bound to {h5}")
    if r["target_space"] != "native_observed_state23" or r["camera_order"] != ["head","left_wrist","right_wrist"]:
        raise ValueError(f"Incorrect native state or camera convention in {receipt_path}")
    case = hashlib.sha256(r["episode_id"].encode()).hexdigest()[:20]
    folder = dest / case
    folder.mkdir()
    shutil.copyfile(receipt_path,folder/"qualification.json")
    receipt_sha = sha256(folder/"qualification.json")
    rows = []
    with h5py.File(h5) as f:
        prompt=f"Grasp {r['requested_sku'].replace('_',' ')} with the left hand."
        for name,expected in (("requested_sku",r["requested_sku"]),("scenario",r["branch"]),("prompt",prompt)):
            if f.attrs.get(name)!=expected:
                raise ValueError(f"Recording {name} disagrees with qualification in {h5}")
        state = np.asarray(f["state23"],np.float32)
        times = np.asarray(f["time_s"],float)
        start, stop = int(r["teacher_start_frame"]), int(r["teacher_end_frame"])
        if (times.ndim != 1 or state.shape != (len(times),23) or not 0 <= start < stop < len(times)
                or not np.isfinite(times).all() or not np.isfinite(state).all() or np.any(np.diff(times)<=0)):
            raise ValueError(f"Invalid native timestamps, states or suffix in {h5}")
        if "camera_time_s" in f:
            cam_time = f["camera_time_s"][:]
        elif all(f"cameras/{view}/time_s" in f for view in VIEWS):
            cam_time = np.stack([f[f"cameras/{view}/time_s"][:] for view in VIEWS],axis=1)
        elif "physics_step" in f and all(f"cameras/{view}/physics_step" in f for view in VIEWS):
            steps = f["physics_step"][:]
            if len(steps)!=len(times) or not all(np.array_equal(steps, f[f"cameras/{v}/physics_step"][:]) for v in VIEWS):
                raise ValueError(f"Missing synchronized camera capture in {h5}")
            cam_time = np.tile(times[:,None],(1,3))
        else:
            raise ValueError(f"No native camera timestamps or synchronized tick receipts: {h5}")
        if cam_time.shape != (len(times),3):
            raise ValueError(f"Wrong camera timestamps in {h5}")
        # Accept native 30 Hz, or exact decimation of a faster regular stream.
        factor = round(1 / (30 * np.median(np.diff(times))))
        if factor < 1 or not np.allclose(np.diff(times), 1/(30*factor), rtol=0, atol=1e-4/factor):
            raise ValueError(f"Unsupported native rate or missing control samples in {h5}")
        views = [f[f"cameras/{v}/rgb"] for v in VIEWS]
        if not all(v.shape[0]==len(times) and len(v.shape)==4 and v.shape[-1]==3 and v.dtype==np.uint8 for v in views):
            raise ValueError(f"Missing RGB capture or shape mismatch in {h5}")
        for t in range(start,stop-50*factor+1,10*factor):
            indices = t+np.arange(51)*factor
            ts = times[indices]
            if max(abs(np.diff(ts)-1/30))>1.e-4 or np.max(np.abs(cam_time[t]-times[t]))>.5/30:
                raise ValueError(f"Native clock alignment failed at {h5}, frame {t}")
            rgb = np.stack([np.asarray(Image.fromarray(v[t]).resize((224,224),Image.Resampling.BILINEAR)) for v in views])
            file = folder/f"{t:06d}.npz"
            np.savez_compressed(file, rgb_t=rgb, state_t=state[t], future_state23=state[indices[1:]],
                                time_s=ts, camera_times_s=cam_time[t])
            row = {k:r[k] for k in ("episode_id","layout_id","split","branch","takeover","requested_sku")}
            row.update(prompt=prompt, anchor=t,
                       future_end_frame=int(indices[-1]), window_file=file.relative_to(dest).as_posix(),
                       window_sha256=sha256(file), physical_receipt=f"{case}/qualification.json",
                       physical_receipt_sha256=receipt_sha)
            rows.append(row)
    if not rows:
        raise ValueError(f"Qualified branch has no complete teacher future: {h5}")
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage=Path(tmp)/"packet";stage.mkdir()
        rows=[]
        for q in sorted(a.root.rglob("qualification.json")):
            rows.extend(extract(q,stage))
        if not rows:
            raise ValueError("No physically qualified native recordings for export")
        with (stage/"native_windows.jsonl").open("x",encoding="utf8") as out:
            for row in rows:
                out.write(json.dumps(row,ensure_ascii=False)+"\n")
        stage.rename(a.out)
    print(json.dumps({"windows":len(rows),"output":str(a.out)}))


if __name__=="__main__":
    main()
