from PIL import Image, ImageDraw
import base64,io,requests,time
url='http://127.0.0.1:18086/v1/chat/completions'
def part(url):return {'type':'image_url','image_url':{'url':url}}
def image(color,fmt='PNG',ocr=False):
 im=Image.new('RGB',(1024,1024) if ocr else (256,256),color)
 if ocr:ImageDraw.Draw(im).text((90,360),'MARS 742',fill='black',font_size=155)
 f=io.BytesIO();im.save(f,fmt);return part('data:image/'+fmt.lower()+';base64,'+base64.b64encode(f.getvalue()).decode())
def ask(text,pics,expect,code=200):
 start=time.time();r=requests.post(url,json={'model':'qwen4-35b-a3b','messages':[{'role':'user','content':pics+[{'type':'text','text':text}]}],'temperature':0,'enable_thinking':False,'max_tokens':32},timeout=55);j=r.json();a=j['choices'][0]['message']['content'] if r.ok else str(j)[:200];print(expect,r.status_code,a,round(time.time()-start,2),j.get('usage',{}).get('prompt_tokens'),j.get('timings',{}).get('cache_n'),flush=True);return r.status_code==code and expect.lower() in a.lower()
q='What is the dominant color in this image? Answer with a single English color word.'
tests=[ask('Reply only OK',[],'OK'),ask(q,[part('https://example.invalid/image.png')],'',400),ask(q,[part('data:image/png;base64,AAAA')],'',400),ask(q,[image('red'), image('blue')],'',400)]
for c in ['red','blue','lime','red']:tests.append(ask(q,[image(c,'JPEG' if c=='lime' else 'PNG')],c if c!='lime' else 'green'))
tests.append(ask('Read the text in this image. Respond with only the text.',[image('white',ocr=True)],'742'))
tests.append(ask('Reply only OK',[],'OK'))
print('RESULT',tests);assert all(tests)
