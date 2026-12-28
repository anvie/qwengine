"""Independent PyTorch CPU equations for the single-image Qwen4 probe."""
import sys, pathlib, struct
import torch as t
import torch.nn.functional as F
from safetensors import safe_open

t.set_num_threads(6)
t.set_grad_enabled(False)
weights={}
for shard in pathlib.Path(sys.argv[1]).glob('*.safetensors'):
    with safe_open(shard,framework='pt',device='cpu') as f:
        for key in f.keys():
            if key.startswith('model.visual.'):
                weights[key[13:]]=f.get_tensor(key)
assert len(weights)==333


def rounded(x):
    return x.bfloat16().float()


def linear(x,key):
    return rounded(F.linear(x,weights[key+'.weight'].float().flatten(1),weights[key+'.bias'].float()))


def layer(x,key):
    return rounded(F.layer_norm(x,(1152,),weights[key+'.weight'].float(),weights[key+'.bias'].float(),1e-6))


def compare(x,file):
    y=t.from_file(file,size=x.numel(),dtype=t.bfloat16).float().view_as(x)
    similarity=F.cosine_similarity(x.flatten(),y.flatten(),dim=0).item()
    relative=((x-y).norm()/x.norm()).item()
    print(file, 'cosine',similarity,'relative_l2',relative,'min_token_cos',F.cosine_similarity(x,y).min().item(),flush=True)
    return similarity>.99 and relative<.15


def validate(prefix):
    pixels=bytearray(pathlib.Path(prefix+'.rgb').read_bytes())
    h,w=struct.unpack('<II',pixels[:8]);n=h*w
    rgb=t.frombuffer(pixels,dtype=t.uint8,offset=8).reshape(h*16,w*16,3).float()/127.5-1
    tiles=rgb.reshape(h//2,2,16,w//2,2,16,3).permute(0,3,1,4,6,2,5).reshape(n,3,1,16,16)
    x=linear(rounded(tiles.repeat(1,1,2,1,1).flatten(1)),'patch_embed.proj')
    coords=t.cartesian_prod(t.arange(h),t.arange(w)).view(h//2,2,w//2,2,2).transpose(1,2).reshape(n,2)
    pos=weights['pos_embed.weight'].float().T.reshape(1,1152,48,48)
    pos=F.interpolate(pos,(h,w),mode='bilinear',align_corners=True)[0].permute(1,2,0)
    x=rounded(x+rounded(pos[coords[:,0],coords[:,1]]))
    phase=(coords.unsqueeze(-1)*10000.**(-t.arange(18)/18.)).flatten(1).repeat(1,2)
    cos,sin=phase.cos(),phase.sin()
    def rotate(x):
        a,b=x.chunk(2,dim=-1)
        return rounded(x*cos+t.cat((-b,a),-1)*sin)
    for i in range(27):
        k=f'blocks.{i}.'
        q,key,v=linear(layer(x,k+'norm1'),k+'attn.qkv').view(n,3,16,72).permute(1,2,0,3)
        q,key=rotate(q),rotate(key)
        out=[]
        for chunk in q.split(128,dim=1):
            s=rounded((chunk@key.transpose(-1,-2))/72**.5)
            out.append(rounded(rounded(s.softmax(-1))@v))
        a=t.cat(out,1).transpose(0,1).reshape(n,1152)
        x=rounded(x+linear(a,k+'attn.proj'))
        z=linear(layer(x,k+'norm2'),k+'mlp.linear_fc1')
        x=rounded(x+linear(rounded(F.gelu(z,approximate='tanh')),k+'mlp.linear_fc2'))
    ok=compare(x,prefix+'.hidden')
    z=linear(layer(x,'merger.norm').view(-1,4608),'merger.linear_fc1')
    y=linear(rounded(F.gelu(z)),'merger.linear_fc2')
    return compare(y,prefix+'.out') and ok


assert all([validate(prefix) for prefix in sys.argv[2:]])
