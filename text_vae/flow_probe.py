import math, json, time
from pathlib import Path
import torch
from torch import nn
from train_vae import ROOT, load_data, load_model, padded, read_json, EOS, PAD, sha256
from eval_vae import text_from_ids

OUT=ROOT/'runs'/'flow_20261217'
D='cuda'
B,STEPS,N=64,2000,256

class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(64,128)
        self.pos=nn.Parameter(torch.randn(64,128)*0.1)
        self.cond=nn.Sequential(nn.Linear(4,128),nn.SiLU(),nn.Linear(128,128))
        block=nn.TransformerEncoderLayer(128,4,384,0.,'gelu',batch_first=True,norm_first=True)
        self.blocks=nn.TransformerEncoder(block,3,enable_nested_tensor=False)
        self.out=nn.Linear(128,64)
        self.register_buffer('index',torch.arange(64))
    def forward(self,x,t,m):
        length=m.sum(1,keepdim=True)
        rel=(length-1-self.index).float()
        features=torch.stack([t.expand_as(rel),torch.sin(math.pi*t).expand_as(rel),rel/64,(rel==0).float()],-1)
        h=self.inp(x)+self.pos+self.cond(features)
        return self.out(self.blocks(h,src_key_padding_mask=~m))

def run(lang):
    torch.manual_seed(1217)
    src=ROOT/'runs'/'2026-12-06_beta002'/lang
    rows,tok,cfg,audit=load_data(lang)
    assert audit['dataset_identity']==read_json(src/'run.json')['data']['dataset_identity']
    vae,_=load_model(src/'final.pt',torch.device(D))
    vae.eval().requires_grad_(False)
    assert cfg==vae.config
    p=OUT/lang
    p.mkdir(parents=True,exist_ok=False)
    def encode(split):
        ids=padded(rows[split],64).to(D)
        mu,lv,m=[torch.cat(parts) for parts in zip(*(vae.encode(a) for a in ids.split(128)))]
        return mu,(lv*.5).exp(),m
    train=encode('train'); val=encode('validation')
    net=Velocity().to(D)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,fused=True)
    def loss(data,g=None):
        ix=torch.randint(len(data[0]),(B,),device=D,generator=g)
        mu,sd,m=[a[ix] for a in data]
        def noise(): return torch.randn(mu.shape,device=D,generator=g)
        z=mu+sd*noise(); e=noise(); t=torch.rand(B,1,device=D,generator=g)
        x=e+t[:,:,None]*(z-e)
        with torch.autocast('cuda',dtype=torch.bfloat16): v=net(x,t,m)
        return (((v.float()-(z-e)).square().mean(-1)*m).sum(1)/m.sum(1)).mean()
    @torch.no_grad()
    def check():
        g=torch.Generator(device=D).manual_seed(508)
        return torch.stack([loss(val,g) for _ in range(8)]).mean().item()
    hist=[[0,None,check()]]; start=time.time(); losses=[]
    print(lang,len(rows['train']),hist,flush=True)
    for i in range(1,STEPS+1):
        opt.param_groups[0]['lr']=.0005*min(1,i/100)*(.55+.45*math.cos(math.pi*i/STEPS))
        opt.zero_grad(set_to_none=True); l=loss(train); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); losses.append(l.detach())
        if i%250==0:
            hist.append([i,torch.stack(losses).mean().item(),check()]); losses=[]
            print(lang,hist[-1],round(time.time()-start,1),flush=True)
            assert math.isfinite(hist[-1][-1])
    torch.save(net.state_dict(),p/'velocity.pt')
    net.eval(); torch.manual_seed(3017)
    reference={r['text'] for r in rows['train']}
    pairs=[]
    with torch.no_grad():
        for _ in range(N//B):
            m=train[2][torch.randint(len(reference) if len(reference)==len(train[2]) else len(train[2]),(B,),device=D)]
            e=torch.randn(B,64,64,device=D); x=e
            for i in range(50): x=x+net(x,torch.full((B,1),i/50,device=D),m)/50
            assert torch.isfinite(x).all()
            def decode(a): return vae.decode(a,m).argmax(-1).masked_fill(~m,PAD).tolist()
            for k,a,b in zip(m.sum(1).tolist(),decode(e),decode(x)):
                row={'length':k}
                for key,ids in [('raw',a),('flow',b)]:
                    text=text_from_ids(ids[:k],tok)
                    row[key]=dict(text=text,ids=ids[:k],eos=ids[k-1]==EOS and not set(ids[:k-1])&{EOS,PAD},bad='\ufffd' in text,copy=text in reference,empty=not text.strip())
                pairs.append(row)
    stats={key:{f:sum(a[key][f] for a in pairs) for f in ('eos','bad','copy','empty')} for key in ('raw','flow')}
    info=dict(lang=lang,train=len(rows['train']),params=sum(a.numel() for a in net.parameters()),history=hist,stats=stats,vae_sha256=sha256(src/'final.pt'))
    (p/'metrics.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    (p/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in pairs),encoding='utf8')
    print(lang,stats,flush=True)

if __name__=='__main__':
    for lang in ['zh','en','fr']: run(lang)
