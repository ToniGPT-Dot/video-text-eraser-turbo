import os, sys, struct, json, subprocess, concurrent.futures, collections
from pathlib import Path
class Pool:
 def __init__(self,detector):
  self.jobs=collections.deque()
  self.workers=[]
  self.index=0
  self.detector=detector
  try:
   for _ in range(3):
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve().parents[2]/'ocr_worker.py'),detector.video_path,json.dumps(detector.sub_areas)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    self.workers.append((p,concurrent.futures.ThreadPoolExecutor(1)))
  except Exception:
   self.close()
   raise
 def send(self,p,frame):
  try:
   p.stdin.write(struct.pack('II',*frame.shape[:2]))
   p.stdin.write(memoryview(frame))
   p.stdin.flush()
   return [tuple(x) for x in json.loads(p.stdout.readline())]
  except (ValueError,OSError):
   return self.detector.detect_subtitle(frame)
 def put(self,n,frame,result):
  p,e=self.workers[self.index%len(self.workers)]
  self.index+=1
  self.jobs.append((n,e.submit(self.send,p,frame)))
  if len(self.jobs)>=6:self.take(result)
 def take(self,result):
  n,f=self.jobs.popleft()
  boxes=f.result()
  if boxes:result[n]=boxes
 def close(self):
  for p,e in self.workers:
   e.shutdown(wait=True)
   try:p.stdin.close()
   except OSError:pass
   try:p.wait(timeout=3)
   except subprocess.TimeoutExpired:p.terminate();p.wait()
   p.stdout.close()
