import json,math,os,sys
def M(a):
 s=sorted(a);n=len(s);return s[n//2] if n%2 else .5*(s[n//2-1]+s[n//2])
def classify(t,v):
 y=[math.log(x) for x in v];n=len(y)
 s=sorted(y);cs=[]
 for i in range(n-1):
  d=s[i+1]-s[i]
  if d>.4:cs.append((d,i))
 cs.sort(reverse=True)
 for g,k in cs:
  h=.5*(s[k]+s[k+1]);lo=[i for i in range(n) if y[i]<=h];hi=[i for i in range(n) if y[i]>h]
  if (len(lo)<2 or len(hi)<2) and g<2.3:continue
  ls=sorted(y[i] for i in lo)
  if any(ls[j+1]-ls[j]>=.69 for j in range(4,len(ls)-5)):continue
  a0,a1=t[lo[0]],t[lo[-1]];b0t,b1t=t[hi[0]],t[hi[-1]]
  ov=min(a1,b1t)-max(a0,b0t);sh=min(a1-a0,b1t-b0t)
  if (g>=.92 and sh>0 and ov>=.3*sh) or (g>=.4 and sh>0 and ov>=.8*sh) or (g>=.69 and b1t-b0t<14 and a1-a0>=.7*(t[-1]-t[0])) or (g>=.92 and len(lo)<.3*n and (a1<=b0t or b1t<=a0)):
   t=[t[i] for i in hi];y=[y[i] for i in hi];break
 n=len(y)
 if n<15 or t[-1]-t[0]<14:return "insufficient_data",None
 y=[M(y[max(0,i-1):i+2]) for i in range(n)]
 b0=M(y[:6])
 if n>400:
  st=n/400.;ix=[int(j*st) for j in range(400)];td=[t[i] for i in ix];yd=[y[i] for i in ix]
 else:ix=list(range(n));td,yd=t,y
 bd=0;bk=0;m=len(td)
 for k in range(6,m-6):
  if td[k-1]-td[0]<10 or td[-1]-td[k]<14:continue
  d=M(yd[k:])-M(yd[:k])
  if d>bd:bd,bk=d,k
 if bd>=.15:
  sp=td[bk];lo_j=6
  while lo_j<n and t[lo_j]<sp-60:lo_j+=1
  bar=max(.12,.2*bd);c=None
  for j in range(lo_j,n):
   w3=[y[k] for k in range(max(0,j-5),j+1) if t[k]>=t[j]-3]
   if len(w3)>=1 and M(w3)>b0+bar:
    w14=[y[k] for k in range(j,min(n,j+25)) if t[k]<=t[j]+14]
    if len(w14)>=2 and M(w14)>b0+bar*.75:c=j;break
  if c is None:c=ix[bk]
  on=None
  w1=[y[k] for k in range(c,min(n,c+10)) if t[k]<=t[c]+5]
  w1t=[t[k] for k in range(c,min(n,c+10)) if t[k]<=t[c]+5]
  w2=[y[k] for k in range(c,min(n,c+25)) if t[c]+5<t[k]<=t[c]+15]
  w2t=[t[k] for k in range(c,min(n,c+25)) if t[c]+5<t[k]<=t[c]+15]
  pr=[y[k] for k in range(max(0,c-25),c) if t[k]>=t[c]-15]
  if not pr:pr=[b0]
  if len(w1)>=1 and len(w2)>=2 and pr:
   m1=M(w1);u1=M(w1t);m2=M(w2);u2=M(w2t)
   if m1-M(pr)<.5*bd and u2>u1 and m2>m1:
    sl=(m2-m1)/(u2-u1)
    if .004<=sl<.05:
     on=u1-(m1-M(pr))/sl
     if on>t[c] or on<t[c]-40:on=None
  if on is None:on=.5*(t[c-1]+t[c]) if c>0 else t[0]
  pre=[i for i in range(n) if t[i]<on];post=[i for i in range(n) if t[i]>=on]
  if len(pre)>=6 and len(post)>=7 and t[pre[-1]]-t[0]>=10 and t[-1]-on>=14:
   lb=M([y[i] for i in pre[-6:]])
   q=len(post)//3
   p1=M([y[i] for i in post[:q]]);p2=M([y[i] for i in post[q:2*q]]);p3=M([y[i] for i in post[2*q:]])
   rec=M(y[-max(3,n//4):]);thr=min(.2,.5*bd);ev=[i for i in post if y[i]>lb+thr]
   if max(p1,p2)-lb>.35 and rec-lb<.3:pass
   elif len(ev)>=5 and len(ev)>=.55*len(post) and t[ev[-1]]-t[ev[0]]>=7:
    ew=[y[i] for i in post if 7<=t[i]-on<=14]
    la=M([y[i] for i in post[-max(3,len(post)//4):]])
    if (len(ew)>=2 and la-M(ew)>.3) or p3-p1>.25:return "sustained_rise",on
    bf=[y[i] for i in range(n) if on-10<=t[i]<on];af=[y[i] for i in range(n) if on<=t[i]<=on+10]
    if len(bf)>=2 and len(af)>=2:J=M(af)-M(bf)
    else:J=M(y[c:c+3])-M(y[max(0,c-3):c])
    if J>=.1:return "step_stable",on
 i=6
 while i<n-1:
  lb=M(y[max(0,i-6):i])
  if y[i]>lb+.25 and y[i+1]>lb+.25:
   j=i
   while j+1<n and y[j+1]>lb+.15:j+=1
   if j-i+1>=2 and t[j]-t[i]>=1 and M(y[i:j+1])-lb>=.35 and t[i-1]-t[0]>=10 and n-i>=7 and t[-1]-t[i]>=14 and abs(M(y[-max(3,n//4):])-lb)<=.3:
    return "spike_recovery",.5*(t[i-1]+t[i])
   i=j+1
  else:i+=1
 for m in (2,3,4,5):
  pb=M(y[:-m])
  if n-m>=6 and M(y[-m:])-pb>.35 and sum(1 for z in y[-m:] if z>pb+.25)>=m-1 and t[-1]-.5*(t[-m-1]+t[-m])<7:
   return "insufficient_data",None
 return "no_change",None
def main():
 a=os.environ.get("MAKEFUN_INPUT_DIR","/input");o=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
 f=sorted(x for x in os.listdir(a) if x.endswith(".in"))
 if not f:return 1
 d=json.load(open(os.path.join(a,f[0])))
 t=[float(x) for x in d["timestamps"]];v=[float(x) for x in d["values"]]
 try:lab,on=classify(t,v)
 except Exception:lab,on="no_change",None
 if on is not None:on=round(min(max(on,t[0]),t[-1]),4)
 os.makedirs(o,exist_ok=True)
 open(os.path.join(o,f[0][:-3]+".out"),"w").write(json.dumps({"label":lab,"onset_time":on})+"\n")
 return 0
if __name__=="__main__":sys.exit(main())
