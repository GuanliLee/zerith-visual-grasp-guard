"""Read native teacher windows only after independent episode admission."""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_window(path):
    with np.load(path, allow_pickle=False) as z:
        rgb, q, future, times, cam = [z[k] for k in
            ("rgb_t", "state_t", "future_state23", "time_s", "camera_times_s")]
    if rgb.shape != (3,224,224,3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected 3 synchronized native head/left/right RGB224 views in {path}")
    if q.shape != (23,) or future.shape != (50,23) or not np.isfinite(q).all() or not np.isfinite(future).all():
        raise ValueError(f"Bad original-state target at {path}")
    if times.shape != (51,) or cam.shape != (3,) or not np.isfinite(times).all() or not np.isfinite(cam).all():
        raise ValueError(f"Missing sensor or state timestamps in {path}")
    if max(abs(np.diff(times)-1/30)) > 1e-4 or max(abs(cam-times[0])) > .5/30:
        raise ValueError(f"Wrong camera clock or discontinuous future in {path}")
    return rgb, q.astype(np.float32), future.astype(np.float32)


def load_index(path, prompts):
    rows = []
    seen = set()
    group_split = {}
    episode_split = {}
    receipts = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            split, group, episode, branch = (row[k] for k in ("split","layout_id","episode_id","branch"))
            if split not in ("train","dev","test") or branch not in ("P0","N0","N1"):
                raise ValueError(f"Bad branch or split in {episode}")
            if row["prompt"] != f"Grasp {row['requested_sku'].replace('_',' ')} with the left hand." or row["prompt"] not in prompts:
                raise ValueError(f"Prompt outside the 24-SKU task mapping: {row['prompt']}")
            if group_split.setdefault(group, split) != split or episode_split.setdefault(episode, split) != split:
                raise ValueError(f"Layout or episode appears in multiple splits: {group}, {episode}")
            key = (episode, row["anchor"])
            if key in seen:
                raise ValueError(f"Duplicate native window: {key}")
            seen.add(key)
            receipt_path = (path.parent / row["physical_receipt"]).resolve()
            if receipt_path not in receipts:
                receipts[receipt_path] = (sha256(receipt_path), json.loads(receipt_path.read_text()))
            digest, receipt = receipts[receipt_path]
            if digest != row["physical_receipt_sha256"] or receipt.get("qualified") is not True:
                raise ValueError(f"Unqualified teacher source: {episode}")
            for field in ("branch","episode_id","split","layout_id","takeover","requested_sku"):
                if receipt[field] != row[field]:
                    raise ValueError(f"Receipt {field} differs from native row: {episode}")
            if not (receipt["teacher_start_frame"] <= row["anchor"] < row["future_end_frame"] <= receipt["teacher_end_frame"]
                    and row["future_end_frame"] - row["anchor"] >= 50):
                raise ValueError(f"Native future crosses the admitted teacher suffix: {episode}")
            if receipt["target_space"] != "native_observed_state23" or receipt["camera_order"] != ["head","left_wrist","right_wrist"]:
                raise ValueError(f"Unsupported observable space: {episode}")
            w = (path.parent / row["window_file"]).resolve()
            if sha256(w) != row["window_sha256"]:
                raise ValueError(f"Window changed: {w}")
            row = {**row, "window_file": str(w)}
            # Test episodes are never decoded by training or exploratory validation.
            if split != "test":
                read_window(w)
            rows.append(row)
    return rows


def build_tree(rows):
    root = {}
    for row in rows:
        node = root
        for field in ("requested_sku", "layout_id", "takeover", "episode_id"):
            node = node.setdefault(row[field], {})
        node.setdefault("windows", []).append(row)
    return root


def pick_window(tree, rng):
    node = tree
    for _ in range(4):
        keys = sorted(node)
        node = node[keys[int(rng.integers(len(keys)))]]
    rows = node["windows"]
    return rows[int(rng.integers(len(rows)))]


def encode_native(row, tokenizer, norm, normalize, task_id):
    rgb, rawstate, target = read_window(row["window_file"])
    state = np.pad(normalize(rawstate, norm["state"]), (0,9)).astype(np.float32)
    actions = np.pad(normalize(target, norm["action"]), ((0,0),(0,9))).astype(np.float32)
    discrete = np.digitize(state, bins=np.linspace(-1,1,257)[:-1])-1
    text = f"Task: {row['prompt']}, State: {' '.join(map(str,discrete))};\nAction: "
    tokens = tokenizer.encode(text, add_bos=True)
    if len(tokens) > 200:
        raise ValueError("Native task/state exceeds parent tokenizer budget")
    mask = np.arange(200) < len(tokens)
    return dict(images=rgb, state=state, actions=actions, valid=np.ones(50,bool),
                tokens=np.pad(np.array(tokens,dtype=np.int64),(0,200-len(tokens))),
                token_mask=mask, task_id=task_id)


def inventory(rows):
    return dict(sorted(collections.Counter(f"{r['split']}/{r['branch']}" for r in rows).items()))
