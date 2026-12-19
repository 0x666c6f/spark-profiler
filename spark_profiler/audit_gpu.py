"""Full-checkpoint Humming audit. Run after calibrate.py in the same directory."""
import json,os,math
from pathlib import Path
import torch
from safetensors import safe_open
from humming import dtypes
from humming.schema.humming import HummingWeightSchema as Schema

root=Path(os.environ['MODEL'])
params=json.loads((root/'params.json').read_text())
index=json.loads((root/'consolidated.safetensors.index.json').read_text())['weight_map']
files={n:safe_open(root/n,framework='pt',device='cpu') for n in set(index.values())}
mx=Schema(b_dtype=dtypes.float4e2m1,bs_dtype=dtypes.float8e8m0,weight_scale_group_size=32)
fp=Schema(b_dtype=dtypes.float3e0m2,bs_dtype=dtypes.float8e5m3,weight_scale_group_size=32,hadamard_block_size=64)
experts=params['moe']['num_experts']
limit=params['squared_relu_tanh_clamp_scale']
batch=torch.load('activations.pt',weights_only=True)
layers=[i for i,c in enumerate(params['hybrid_layer_pattern']) if c=='E']
assert len(layers)==len(batch)==28
torch.set_float32_matmul_precision('highest')
torch.set_num_threads(4)

def stats(x,y):
    return torch.stack([z.sum(dtype=torch.float64) for z in ((x-y).square(),x.square(),y.square(),x*y)])

def metrics(s):
    err,x,y,xy=s.tolist()
    return dict(nmse=err/x,relative_l2=math.sqrt(err/x),cosine_distance=1-xy/math.sqrt(x*y))

def matrices(layer,ids,name):
    def read(field):
        keys=[f'layers.{layer-1}.experts.{i}.{name}.{field}' for i in ids]
        return torch.stack([files[index[k]].get_tensor(k) for k in keys]).cuda()
    packed=read('weight')
    scales=read('weight_scale')
    x=mx.dequant_tensors(dict(weight=packed.view(torch.int32),weight_scale=scales.view(torch.float8_e8m0fnu)))
    q=mx.quant_tensor(x,fp,torch.bfloat16)
    y=fp.dequant_tensors(q)
    delta=packed.numel()+scales.numel()-sum(t.numel()*t.element_size() for t in q.values())
    return (x,y),delta

def measure(layer,data):
    inputs,ids,weights=data
    assert inputs.dtype==torch.bfloat16 and inputs.ndim==2
    inputs=inputs.cuda().float()
    outputs=torch.zeros((2,*inputs.shape),device='cuda')
    totals=torch.zeros((2,4),device='cuda',dtype=torch.float64)
    cost=0
    active=weights!=0
    assert ((ids[active]>=0)&(ids[active]<experts)).all()
    for start in range(0,experts,8):
        group=range(start,min(start+8,experts))
        up,a=matrices(layer,group,'w1')
        down,b=matrices(layer,group,'w2')
        cost+=a+b
        totals[0]+=stats(*up)
        totals[1]+=stats(*down)
        rows,slots=torch.where(active & (ids>=start) & (ids<group.stop))
        local=(ids[rows,slots]-start).long().cuda()
        scales=weights[rows,slots].float().cuda()[:,None]
        rows=rows.cuda()
        for j,(u,d) in enumerate(zip(up,down)):
            z=torch.bmm(u[local],inputs[rows,:,None])
            z=(limit*torch.tanh(z/limit)).bfloat16().relu().square().float()
            v=torch.bmm(d[local],z).squeeze(-1)
            outputs[j].index_add_(0,rows,v*scales)
    return dict(global_index=layer,checkpoint_layer=layer-1,experts=experts,delta_bytes=cost,
                w13=metrics(totals[0]),w2=metrics(totals[1]),output=metrics(stats(*outputs)))

scores={}
for i,(layer,data) in enumerate(zip(layers,batch)):
    row=measure(layer,data)
    row.update(block=sum(c in "M*" for c in params["hybrid_layer_pattern"][:layer])-1,ordinal=i,nmse=row['output']['nmse'])
    for unit,size in [('GB',10**9),('GiB',2**30)]:
        row['nmse_per_'+unit]=row['nmse']*size/row['delta_bytes']
    print(row,flush=True)
    scores[str(layer)]=row
    Path('partial.json').write_text(json.dumps(scores,allow_nan=False))
scores['provenance']=dict(model=str(root),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
    calibration=json.loads(Path('calibration.json').read_text()),pattern=params['hybrid_layer_pattern'],
    method='Eager int4 vLLM production protection, fixed observed routing. Humming MXFP4 E2M1/E8M0 vs FP3 E0M2/E5M3 group 32 Hadamard 64. FP32 dequantized projections, BF16 clamped ReLU squared, latent routed output before shared branch. FP64 reductions. No logits.')
Path('sensitivity_scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
