"""Train/evaluate original-24 left/10000 on physically qualified teacher data."""
import argparse
import collections
import itertools
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from torch.utils.data import default_collate

# The original runtime executes this script with runpy; add its sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SEED, read
from data_pipeline import Samples, normalize, observation, regression_loss
from native_windows import build_tree, encode_native, inventory, load_index, pick_window, sha256
from preflight_left import PARENT, PARENT_SHA
from openpi.models.pi0_config import Pi0Config
from train import Policy

KEYS = ("images","state","actions","valid","tokens","token_mask","task_id")


class MixedData:
    def __init__(self, index):
        import sentencepiece
        self.old = Samples("left")
        self.old_val = Samples("left",split="validation")
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(ROOT/"assets/paligemma_tokenizer.model"))
        self.tasks = {r["prompt"]:r["task_id"] for r in self.old.rows}
        self.rows = load_index(index, self.tasks)
        self.tree = {b:build_tree([r for r in self.rows if r["split"]=="train" and r["branch"]==b])
                     for b in ("P0","N0","N1")}
        self.old_sku = collections.defaultdict(list)
        for r in self.old.rows:
            self.old_sku[r["prompt"]].append(r)
        self.old_skus = sorted(self.old_sku)

    def native(self,r):
        return encode_native(r,self.tokenizer,self.old.norm,normalize,self.tasks[r["prompt"]])

    def sample(self,pool,step,i):
        tag = ("old","P0","N0","N1").index(pool)
        rng = np.random.default_rng(np.random.SeedSequence([SEED,step,tag,i]))
        if pool == "old":
            rows = self.old_sku[self.old_skus[int(rng.integers(len(self.old_skus)))]]
            r=rows[int(rng.integers(len(rows)))]
            return self.old.item(r,int(rng.integers(r["length"]-1)))
        return self.native(pick_window(self.tree[pool],rng))

    def validation(self):
        # Fixed small diagnostics on original held-out episodes and new dev
        # families. No test rows. Never used to discard failed physical runs.
        by_sku = collections.defaultdict(list)
        for r in self.old_val.rows:
            by_sku[r["prompt"]].append(r)
        for sku in sorted(by_sku):
            r = sorted(by_sku[sku],key=lambda x:x["episode_id"])[0]
            t = (r["length"]-2)//2
            yield "old", self.old_val.item(r,t)
        by_family = collections.defaultdict(list)
        for r in self.rows:
            if r["split"]=="dev":
                by_family[r["branch"],r["requested_sku"],r["layout_id"],r["takeover"]].append(r)
        for key, group in sorted(by_family.items()):
            r = sorted(group,key=lambda v:(v["episode_id"],v["anchor"]))[0]
            yield key[0], self.native(r)


def batch(items):
    return default_collate([{k:v[k] for k in KEYS} for v in items])


@torch.no_grad()
def evaluate(model,data,run,step):
    model.eval()
    losses=collections.defaultdict(list)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(SEED+101)
        for pool,item in data.validation():
            b=batch([item])
            target=b["actions"].cuda()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                err=model(observation(b),target,noise=torch.randn_like(target),
                          time=torch.full((1,),.5,device=target.device))
                loss=regression_loss(err,b["valid"].cuda())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite validation")
            losses[pool].append(float(loss))
    result={k:{"n":len(v),"flow_mse":float(np.mean(v))} for k,v in losses.items()}
    log(run/"validation.jsonl",{"additional_updates":step,"groups":result,"closed_loop":False})
    model.train()


def log(path,rec):
    with path.open("a") as out:
        out.write(json.dumps(rec,allow_nan=False)+"\n")
    print(json.dumps(rec,allow_nan=False),flush=True)


def save(run,model,optimizer,step):
    out=run/f"step_{step:06d}"
    tensor_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
    need=4*tensor_bytes+2*1024**3
    if shutil.disk_usage(run).free<need:
        raise RuntimeError(f"Insufficient free space for resumable checkpoint in {run}: require {need} bytes")
    with tempfile.TemporaryDirectory(dir=run) as temp:
        stage=Path(temp)/"checkpoint"; stage.mkdir()
        safetensors.torch.save_model(model,str(stage/"model.safetensors"))
        torch.save(optimizer.state_dict(),stage/"optimizer.pt")
        receipt={"additional_updates":step,"parent_step":10000,"model_sha256":sha256(stage/"model.safetensors")}
        (stage/"receipt.json").write_text(json.dumps(receipt))
        stage.rename(out)
    log(run/"checkpoints.jsonl",dict(path=str(out),**receipt))
    return receipt


def coverage24(data):
    expected=set(data.tasks)
    train_rows=[r for r in data.rows if r["split"]=="train"]
    missing={b:sorted(expected-{r["prompt"] for r in train_rows if r["branch"]==b}) for b in ("N0","N1")}
    missing={b:rows for b,rows in missing.items() if rows}
    if len(expected)!=24 or missing:
        raise ValueError(f"Original-24 train SKU/negative coverage incomplete: {missing}")
    dev_rows=[r for r in data.rows if r["split"]=="dev"]
    train_layouts={r["layout_id"] for r in train_rows}
    dev_layouts={r["layout_id"] for r in dev_rows}
    if not dev_layouts or train_layouts & dev_layouts:
        raise ValueError("No independent development layout")
    return dict(train_layouts=sorted(train_layouts),dev_layouts=sorted(dev_layouts),training_skus=24,
                train_branches={b:len({r["prompt"] for r in train_rows if r["branch"]==b}) for b in ("P0","N0","N1")})


def campaign_coverage(data):
    basic=coverage24(data)
    skus={r["requested_sku"] for r in data.rows}
    expected=set(itertools.product(skus,("train","dev"),("rest_open","approach_preclose"),("P0","N0","N1")))
    actual={(r["requested_sku"],r["split"],r["takeover"],r["branch"]) for r in data.rows}
    missing=sorted(expected-actual)
    if len(skus)!=24 or missing:
        raise ValueError(f"Original-24 full campaign incomplete: {missing}")
    episodes={(r["episode_id"],r["physical_receipt_sha256"]) for r in data.rows}
    return {**basic,"complete_condition_cells":288,"qualified_episodes":len(episodes),
            "source_layouts_by_split":{s:sorted({r["layout_id"] for r in data.rows if r["split"]==s}) for s in ("train","dev")}}


def train(args):
    if args.micro_batch<1 or 8%args.micro_batch or args.steps<0 or args.lr<=0 or args.hold_weight<=0:
        raise ValueError("micro-batch must divide 8; rates and hold weight must be positive")
    if args.arm=="A" and args.steps:
        raise ValueError("A is frozen; use --arm A --steps 0")
    if args.arm!="A" and not args.steps:
        raise ValueError("Specify positive additional updates for A+ or B")
    root=args.run_dir.resolve()
    if root.is_relative_to(PARENT.resolve()):
        raise ValueError("Use a separate run for this experiment")
    data=MixedData(args.index.resolve())
    coverage=campaign_coverage(data) if args.require_complete_campaign else (coverage24(data) if args.require_full24 else {})
    if args.arm=="B" and not all(data.tree[x] for x in ("N0","N1")):
        raise ValueError("B requires admitted original-24 N0 and N1 training windows")
    norm=ROOT/"prepared/left/normalization.json"
    norm_sha=sha256(norm)
    if norm_sha!=read(PARENT/"config.json")["normalization_sha256"] or norm_sha!=sha256(PARENT/"step_010000/normalization.json"):
        raise ValueError("Original normalization changed")
    weights=PARENT/"step_010000/model.safetensors"
    if sha256(weights)!=PARENT_SHA:
        raise ValueError("Parent model differs from left/10000")
    if not torch.cuda.is_available() or not os.getenv("GPU_SCHEDULER_RESERVATION_ID"):
        raise RuntimeError("Launch within the allocated GPU reservation")
    recipe=dict(arm=args.arm,parent_sha256=PARENT_SHA,normalization_sha256=norm_sha,
                native_index_sha256=sha256(args.index),native_inventory=inventory(data.rows),
                native_release_sha256=sha256(args.index.parent/"release.json"),
                seed=SEED,lr=args.lr,hold_weight=args.hold_weight,micro_batch=args.micro_batch,
                required_coverage=coverage,
                validation_every=args.validate_every,
                objective="mean(48 positive) + hold_weight * mean(16 N0/N1)",
                loss_weights_when_new_P0_present={"old":.5/(1+args.hold_weight),"P0":.5/(1+args.hold_weight),
                                                "N0_N1":args.hold_weight/(1+args.hold_weight)},
                original_replay_slots=24 if data.tree["P0"] else 48,new_p0_slots=24 if data.tree["P0"] else 0,
                hold_slots={"N0":8,"N1":8} if args.arm=="B" else {},new_optimizer="AdamW",parent_step=10000,
                sources={f:sha256(Path(__file__).with_name(f)) for f in ("native_windows.py","train_refusal.py")})
    start=0
    if args.resume:
        if json.loads((root/"recipe.json").read_text())!=recipe:
            raise ValueError("Resume recipe or index mismatch")
        checkpoints=sorted(p for p in root.glob("step_[0-9]*") if (p/"receipt.json").is_file())
        if checkpoints:
            ck=checkpoints[-1];receipt=json.loads((ck/"receipt.json").read_text())
            start=receipt["additional_updates"]
            weights=ck/"model.safetensors"
            if start>args.steps or sha256(weights)!=receipt["model_sha256"]:
                raise ValueError("Incomplete or mismatching resume checkpoint")
        # Keep abandoned work in an audit file, then continue from committed state.
        for name in ("metrics.jsonl","validation.jsonl"):
            path=root/name
            if not path.exists():
                continue
            lines=path.read_text().splitlines()
            keep=[s for s in lines if json.loads(s)["additional_updates"]<=start]
            if name=="validation.jsonl" and start in (0,args.steps):
                keep=[s for s in keep if json.loads(s)["additional_updates"]<start]
            if keep!=lines:
                shutil.copyfile(path,root/f"{name}.interrupted_{time.time_ns()}")
                path.write_text("".join(s+"\n" for s in keep))
    else:
        root.mkdir(parents=True,exist_ok=False)
        (root/"recipe.json").write_text(json.dumps(recipe,indent=2))
    cfg=Pi0Config(pi05=True,dtype="float32",action_dim=32,action_horizon=50,max_token_len=200,
                  discrete_state_input=True,pytorch_compile_mode=None)
    torch.set_num_threads(4);torch.set_float32_matmul_precision("high")
    model=Policy(cfg)
    safetensors.torch.load_model(model,str(weights),strict=True)
    model=model.cuda()
    if args.arm=="A":
        evaluate(model,data,root,0)
        return
    if args.resume and start==args.steps:
        if args.validate:
            evaluate(model,data,root,start)
        return
    model.requires_grad_(True);model.gradient_checkpointing_enable()
    params=list(model.parameters())
    optimizer=torch.optim.AdamW(params,lr=args.lr,betas=(.9,.95),eps=1e-8,weight_decay=.01,foreach=False)
    if args.resume and start:
        optimizer.load_state_dict(torch.load(ck/"optimizer.pt",map_location="cpu",weights_only=True))
    if args.validate and start==0:
        evaluate(model,data,root,0)
    model.train()
    counts=[("old",recipe["original_replay_slots"]),("P0",recipe["new_p0_slots"])]
    if args.arm=="B":
        counts += [("N0",8),("N1",8)]
    for step in range(start+1,args.steps+1):
        optimizer.zero_grad(set_to_none=True)
        means={}
        for pool,n in counts:
            if not n:
                continue
            loss_sum=0.
            for ix in range(0,n,args.micro_batch):
                b=batch([data.sample(pool,step,i) for i in range(ix,ix+args.micro_batch)])
                # Same positive samples AND diffusion noise for A+ and B.
                pool_id=("old","P0","N0","N1").index(pool)
                torch.manual_seed(SEED+4096*step+64*pool_id+ix)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    value=regression_loss(model(observation(b),b["actions"].cuda()),b["valid"].cuda())
                if not torch.isfinite(value):
                    raise FloatingPointError("Nonfinite native training loss")
                scale=args.micro_batch/48 if pool in ("old","P0") else args.micro_batch*args.hold_weight/16
                (value*scale).backward()
                loss_sum+=float(value.detach())*args.micro_batch
            means[pool]=loss_sum/n
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if not grad>0:
            raise FloatingPointError("No gradient")
        optimizer.step()
        log(root/"metrics.jsonl",dict(additional_updates=step,loss_by_pool=means,grad_norm=float(grad)))
        if step in (1,args.steps) or (args.save_every>0 and step%args.save_every==0):
            save(root,model,optimizer,step)
        if args.validate and args.validate_every>0 and step%args.validate_every==0 and step<args.steps:
            evaluate(model,data,root,step)
    if args.validate:
        evaluate(model,data,root,args.steps)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=["A","A+","B"],required=True)
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--steps",type=int,required=True,help="total additional updates in this new run")
    parser.add_argument("--lr",type=float,default=2.5e-6)
    parser.add_argument("--hold-weight",type=float,default=1.)
    parser.add_argument("--micro-batch",type=int,default=4)
    parser.add_argument("--save-every",type=int,default=100)
    parser.add_argument("--validate",action="store_true")
    parser.add_argument("--validate-every",type=int,default=100)
    parser.add_argument("--require-full24",action="store_true",help="require N0/N1 for every original SKU and a separate development layout")
    parser.add_argument("--require-complete-campaign",action="store_true",help="require all 288 original SKU/split/takeover/branch cells")
    parser.add_argument("--resume",action="store_true")
    train(parser.parse_args())
