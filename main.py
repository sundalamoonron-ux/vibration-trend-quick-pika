import json,os
from math import log
from statistics import median as M
def C(t,v):
 y=[log(x)for x in v];n=len(y);s=sorted(y)
 G=sorted([(s[i+1]-s[i],i)for i in range(n-1)if s[i+1]-s[i]>.4],reverse=True)
 for g,k in G:
  h=.5*(s[k]+s[k+1]);L=[i for i in range(n)if y[i]<=h];H=[i for i in range(n)if y[i]>h]
  q=sorted(y[i]for i in L)
  if any(q[j+1]-q[j]>=.69 for j in range(4,len(q)-5)):continue
  a,b=t[L[0]],t[L[-1]];d,e=t[H[0]],t[H[-1]];o=min(b,e)-max(a,d);p=min(b-a,e-d)
  if(g>=.92 and p>0 and o>=.3*p)or(g>=.4 and p>0 and o>=.8*p)or(g>=.69 and e-d<14 and b-a>=.7*(t[-1]-t[0])):
   t=[t[i]for i in H];y=[y[i]for i in H];break
 n=len(y)
 if n<15 or t[-1]-t[0]<14:return'insufficient_data',None
 y=[M(y[max(0,i-1):i+2])for i in range(n)]
 b=M(y[:6])
 x=[int(j*n/400)for j in range(400)]if n>400 else list(range(n));u=[t[i]for i in x];w=[y[i]for i in x]
 m=len(u);B=0;K=0
 for k in range(6,m-6):
  if u[k-1]-u[0]<10 or u[-1]-u[k]<14:continue
  e=M(w[k:])-M(w[:k])
  if e>B:B,K=e,k
 if B>=.15:
  p=u[K];j=6
  while j<n and t[j]<p-60:j+=1
  r=max(.12,.2*B);c=None
  for j in range(j,n):
   z=[y[k]for k in range(max(0,j-5),j+1)if t[k]>=t[j]-3]
   if z and M(z)>b+r:
    f=[y[k]for k in range(j,min(n,j+25))if t[k]<=t[j]+14]
    if len(f)>=2 and M(f)>b+r*.75:c=j;break
  if c is None:c=x[K]
  o=.5*(t[c-1]+t[c])if c else t[0]
  P=[i for i in range(n)if t[i]<o];Q=[i for i in range(n)if t[i]>=o]
  if len(P)>=6 and len(Q)>=7 and t[P[-1]]-t[0]>=10 and t[-1]-o>=14:
   L=M([y[i]for i in P[-6:]]);q=len(Q)//3
   A=M([y[i]for i in Q[:q]]);D=M([y[i]for i in Q[q:2*q]]);E=M([y[i]for i in Q[2*q:]])
   R=M(y[-max(3,n//4):]);H=min(.2,.5*B);V=[i for i in Q if y[i]>L+H]
   if max(A,D)-L>.35 and R-L<.3:pass
   elif len(V)>=5 and len(V)>=.55*len(Q) and t[V[-1]]-t[V[0]]>=7:
    W=[y[i]for i in Q if 7<=t[i]-o<=14];S=M([y[i]for i in Q[-max(3,len(Q)//4):]])
    if(len(W)>=2 and S-M(W)>.3)or E-A>.25:return'sustained_rise',o
    G=[y[i]for i in range(n)if o-10<=t[i]<o];F=[y[i]for i in range(n)if o<=t[i]<=o+10]
    J=M(F)-M(G)if len(G)>=2 and len(F)>=2 else M(y[c:c+3])-M(y[max(0,c-3):c])
    if J>=.1:return'step_stable',o
 i=6
 while i<n-1:
  L=M(y[max(0,i-6):i])
  if y[i]>L+.25 and y[i+1]>L+.25:
   j=i
   while j+1<n and y[j+1]>L+.15:j+=1
   if j-i+1>=2 and t[j]-t[i]>=1 and M(y[i:j+1])-L>=.35 and t[i-1]-t[0]>=10 and n-i>=7 and t[-1]-t[i]>=14 and abs(M(y[-max(3,n//4):])-L)<=.3:return'spike_recovery',.5*(t[i-1]+t[i])
   i=j+1
  else:i+=1
 for m in(2,3,4,5):
  P=M(y[:-m])
  if n-m>=6 and M(y[-m:])-P>.35 and sum(z>P+.25 for z in y[-m:])>=m-1 and t[-1]-.5*(t[-m-1]+t[-m])<7:return'insufficient_data',None
 return'no_change',None
if __name__=='__main__':
 a=os.getenv('MAKEFUN_INPUT_DIR','/input');o=os.getenv('MAKEFUN_OUTPUT_DIR','/output')
 f=[x for x in sorted(os.listdir(a))if'.in'in x]
 d=json.load(open(a+'/'+f[0]));t,v=d['timestamps'],d['values']
 try:l,n=C(t,v)
 except:l,n='no_change',None
 os.makedirs(o,exist_ok=True)
 open(o+'/'+f[0][:-3]+'.out','w').write(json.dumps({'label':l,'onset_time':n})+'\n')
