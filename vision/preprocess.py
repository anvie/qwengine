"""Static RGB image adapter. Writes little-endian patch grid and raw RGB8 pixels."""
import argparse
import math
import struct
from PIL import Image, ImageOps


def resize_grid(w, h, max_pixels):
    if not 65536 <= max_pixels <= 1024**2 or max(w,h) > 200*min(w,h):
        raise ValueError('invalid image budget or aspect ratio')
    a,b = (max(1,round(v/32)) for v in (w,h))
    if a*b*1024 > max_pixels:
        scale = math.sqrt(max_pixels/(w*h))
        a,b = (max(1,math.floor(v*scale/32)) for v in (w,h))
    elif a*b < 64:
        scale = math.sqrt(65536/(w*h))
        a,b = (math.ceil(v*scale/32) for v in (w,h))
    if a*b*1024 > max_pixels:
        raise ValueError('rounded size exceeds budget')
    return 32*a,32*b


def prepare(path, dest, budget):
    with Image.open(path) as im:
        if im.width*im.height > 32000000 or getattr(im,'n_frames',1)!=1:
            raise ValueError('expected single image <= 32 MP')
        rgb=ImageOps.exif_transpose(im).convert('RGB')
        img=rgb.resize(resize_grid(*rgb.size,budget),Image.Resampling.BICUBIC)
        with open(dest,'xb') as out:
            out.write(struct.pack('<II',img.height//16,img.width//16))
            out.write(img.tobytes())


if __name__=='__main__':
    import sys, io, base64, signal
    if sys.argv[1:]==['--inline']:
        signal.alarm(12)
        try:
            header,data=sys.stdin.buffer.read(8*1024*1024+1).split(b',',1)
            expected={b'data:image/png;base64':'PNG',b'data:image/jpeg;base64':'JPEG'}[header]
            with Image.open(io.BytesIO(base64.b64decode(data,validate=True)),formats=[expected]) as image:
                if image.width*image.height>16000000 or getattr(image,'n_frames',1)!=1:
                    raise ValueError('image size')
                rgb=ImageOps.exif_transpose(image).convert('RGB')
                img=rgb.resize(resize_grid(*rgb.size,1024**2),Image.Resampling.BICUBIC)
                sys.stdout.buffer.write(struct.pack('<II',img.height//16,img.width//16)+img.tobytes())
        except Exception:
            sys.exit(1)
        sys.exit(0)
    p=argparse.ArgumentParser()
    p.add_argument('image');p.add_argument('output')
    p.add_argument('--max-pixels',type=int,default=1024**2)
    args=p.parse_args();prepare(args.image,args.output,args.max_pixels)
