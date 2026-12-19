"""Launch optional GPU tools in the current Python environment."""
import os
from pathlib import Path
import subprocess
import sys
env=dict(os.environ,MODEL=sys.argv[1],PYTHONDONTWRITEBYTECODE='1')
for name in ('ONLINE_INT4','INT4_LM_HEAD','INT4_MSE_CLIP','KEEP_ATTN','KEEP_LATENT'):
    env['VLLM_ML5_'+name]='1'
env['VLLM_ML5_INT4_GROUP_SIZE']='32'
for name in ('ONLINE_MXFP8','FP8_LM_HEAD','MTP_INT4_HEAD'):
    env.pop('VLLM_ML5_'+name,None)
for script in ('calibrate','audit_gpu'):
    subprocess.run([sys.executable,'-Bu',Path(__file__).with_name(script+'.py')],env=env,check=True)
