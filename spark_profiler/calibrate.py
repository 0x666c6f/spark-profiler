"""Collect calibration inputs with a compatible vLLM build."""
import os
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
import inspect,json,torch
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts as Experts

prompts=[
 'Implement a Python LRU cache with a dictionary and a doubly linked list. Explain eviction.',
 'Why does this Rust code fail? let s = String::from("a"); let t = s; println!("{s}");',
 'Prove by induction that the sum of the first n odd integers equals n squared.',
 'Un train part de Lyon à midi à 80 km/h. Un autre le suit à 14 h à 120 km/h. Quand le rejoint-il ?',
 'Explique en français comment les marées influencent la vie dans un estuaire.',
 'Write a friendly letter to a neighbor about organizing a community garden this spring.']
model=LLM(model=os.environ['MODEL'],tokenizer_mode='mistral',config_format='mistral',load_format='mistral',
          enforce_eager=True,max_model_len=4096,max_num_seqs=16,kv_cache_memory_bytes=2**30,
          mm_encoder_attn_backend='TORCH_SDPA',disable_log_stats=True)
original=Experts.apply
sig=inspect.signature(original)
batch=[]
def record(*args,**kwargs):
    a=sig.bind(*args,**kwargs).arguments
    assert not a['apply_router_weight_on_input']
    batch.append(tuple(a[k].cpu().clone() for k in ('hidden_states','topk_ids','topk_weights')))
    return original(*args,**kwargs)
Experts.apply=record
results=model.generate(prompts,SamplingParams(temperature=0,max_tokens=1))
lengths=[len(r.prompt_token_ids) for r in results]
print(lengths,len(batch),[x.shape for x in batch[0]])
assert len(batch)==28 and all(len(x)==sum(lengths) for x,i,w in batch)
torch.save(batch,'activations.pt')
with open('calibration.json','w') as stream:
    stream.write(json.dumps(dict(prompts=prompts,lengths=lengths)))
