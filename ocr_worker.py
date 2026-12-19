import os,sys,struct,json
out=os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
import numpy as np
from backend.tools.subtitle_detect import SubtitleDetect
d=SubtitleDetect(sys.argv[1],json.loads(sys.argv[2]))
while True:
 header=sys.stdin.buffer.read(8)
 if not header:break
 h,w=struct.unpack('II',header)
 a=np.frombuffer(sys.stdin.buffer.read(h*w*3),dtype=np.uint8).reshape(h,w,3)
 out.write(json.dumps(d.detect_subtitle(a)).encode()+b'\n')
