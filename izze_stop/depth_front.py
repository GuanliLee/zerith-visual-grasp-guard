"""Associate RGB detections to a calibrated shelf volume using registered optical-axis depth."""
import numpy as np

def shelf_mask(depth,K,T,base,radius,half_height):
    # Align sample coordinates with the native camera. Depth is expressed along optical Z.
    stride=3
    z=depth[::stride,::stride]
    v,u=np.indices(z.shape,dtype=np.float32)
    valid=np.isfinite(z)&(z>.018)&(z<2.5)
    z=np.where(valid,z,0)
    xyz=np.stack(((u*stride-K[0,2])/K[0,0]*z,(v*stride-K[1,2])/K[1,1]*z,z),axis=-1)
    world=xyz@T[:3,:3].T+T[:3,3]
    off=world-base
    return valid&(off[:,:,2]>.004)&(off[:,:,2]<2*half_height+.014)&((off[:,:,0]**2+off[:,:,1]**2)<(radius+.013)**2)

def choose(boxes,mask):
    H,W=mask.shape;total=int(mask.sum())
    if total<12:return None,[]
    kept=[];log=[]
    for b in boxes:
        if b['score']<.50 or b['margin']<.16:continue
        x,y,X,Y=np.clip(np.rint(np.array(b['xyxy'])*[W,H,W,H]),0,[W,H,W,H]).astype(int)
        sub=mask[y:Y,x:X];area=sub.size
        if not area:continue
        count=int(sub.sum());purity=count/area;coverage=count/total
        if count<12 or purity<.36 or coverage<.40:continue
        affinity=(2*purity*coverage/(purity+coverage))*b['score']**.35
        kept.append((affinity,b));log.append(dict(sku=b['sku'],score=b['score'],purity=purity,coverage=coverage,affinity=affinity))
    kept.sort(key=lambda item:-item[0])
    if not kept:return None,log
    score,box=kept[0]
    if any(b['sku']!=box['sku'] and s>=.84*score for s,b in kept[1:]):return None,log
    return box,log
