"""Export a playable baseline/guidance comparison and temporal contact sheet."""
import argparse
import html
import json
from pathlib import Path
import subprocess
import numpy as np
import imageio
from PIL import Image,ImageDraw

def main(out):
    inputs=[out/m/'video.mp4' for m in ['baseline','physical_guidance']]
    command=['ffmpeg','-y','-v','error','-filter_complex_threads','1']
    for path in inputs:command+=['-i',str(path)]
    filters="[0:v]pad=iw:ih+32:0:32:black,drawtext=text='TI2V-Zero baseline':fontsize=16:fontcolor=white:x=8:y=8[a];[1:v]pad=iw:ih+32:0:32:black,drawtext=text='ST-JEPA-SCORE guidance':fontsize=16:fontcolor=white:x=8:y=8[b];[a][b]hstack=inputs=2[v]"
    subprocess.run(command+['-filter_complex',filters,'-map','[v]','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2',str(out/'comparison.mp4')],check=True)
    videos=[]
    for path in inputs:
        reader=imageio.get_reader(path);videos.append([frame for frame in reader]);reader.close()
    assert len(videos[0])==len(videos[1])
    ids=np.rint(np.linspace(0,len(videos[0])-1,min(7,len(videos[0])))).astype(int)
    sheet=Image.new('RGB',(256*len(ids),2*288),'white');draw=ImageDraw.Draw(sheet)
    for row,frames in enumerate(videos):
        for col,index in enumerate(ids):
            sheet.paste(Image.fromarray(frames[index]),(col*256,row*288+32));draw.text((col*256+8,row*288+8),f'{["Baseline","Guidance"][row]} frame {index}',fill='black')
    sheet.save(out/'frames.jpg')
    config=json.loads((out/'experiment.json').read_text())
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>TI2V comparison</title><h1>TI2V-Zero / ST-JEPA-SCORE</h1><p>'+html.escape(config['prompt'])+'</p><video controls preload="metadata" src="comparison.mp4"></video><p><a href="frames.jpg">Frame comparison</a></p><p>Physical improvement has not been evaluated.</p>')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
