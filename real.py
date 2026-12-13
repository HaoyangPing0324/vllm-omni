import torch,time,sys,hashlib
import vllm_omni
from diffusers.models.autoencoders import AutoencoderKLWan
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import install_wan_vae_fastpath, forwards as fp
dtype=getattr(torch,sys.argv[1])
print(torch.__version__,torch.cuda.get_device_name(),torch.backends.cudnn.version(),flush=True)
torch.manual_seed(144)
m=AutoencoderKLWan(base_dim=48,z_dim=16,dim_mult=[1,2,4,4],num_res_blocks=2,temperal_downsample=[False,True,True],is_residual=False).to('cuda',dtype).eval()
if len(sys.argv)<3: print(install_wan_vae_fastpath(m),flush=True)
@torch.inference_mode()
def run(h,w):
    x=torch.randn(1,16,3,h,w,device='cuda',dtype=dtype)
    for i in range(6):
        fp.reset_probe_stats()
        torch.cuda.synchronize()
        t=time.monotonic()
        y=m.decode(x).sample
        torch.cuda.synchronize()
        dur=time.monotonic()-t
        print(h,w,i, round(1000*dur,2),fp.probe_stats(),hashlib.sha256(y.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),flush=True)
run(8,12)
run(40,64)
run(60,104)
