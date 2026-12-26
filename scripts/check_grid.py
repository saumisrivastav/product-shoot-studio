"""Checker / seed-square knits: 2D texture autocorrelation for square size and grid phase vs centre front.
Usage: python3 check_grid.py IMAGE x0,y0,x1,y1 CENTRE_X"""
import sys, numpy as np, cv2, json
img=cv2.imread(sys.argv[1]); x0,y0,x1,y1=map(int,sys.argv[2].split(',')); cx=float(sys.argv[3])
g=cv2.cvtColor(img[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(float)
g=cv2.GaussianBlur(g,(0,0),1.5)
hp=g-cv2.GaussianBlur(g,(0,0),3); tex=cv2.GaussianBlur(np.abs(hp),(0,0),5)
tex=tex/cv2.GaussianBlur(tex,(0,0),80)
def per(p,lo,hi):
    p=p-p.mean(); ac=np.correlate(p,p,'full')[len(p)-1:]; ac/=ac[0]
    k=lo+np.argmax(ac[lo:hi]); return int(k), round(float(ac[k]),3)
# 2D autocorr of texture map: checker -> peaks at (P,P) diagonal; square = P/2... find best diagonal shift
t=tex-tex.mean(); F=np.fft.fft2(t); ac=np.real(np.fft.ifft2(F*np.conj(F))); ac/=ac[0,0]
best=None
for dx in range(40,260):
  for dy in range(40,260):
    v=ac[dy,dx]
    if best is None or v>best[0]: best=(v,dx,dy)
# square size = half checker period along each axis if diagonal peak is (s,s) -> neighbours of same type at (s,s) diagonal
v,dx,dy=best
# phase: fold columns of checker-signed texture
s=dx  # diagonal neighbour offset = one square in x and y
res={"diag_peak":[int(dx),int(dy),round(float(v),3)]}
# column boundaries via product of row-signed folding: multiply each row band sign
H,Wd=tex.shape
yy=np.arange(H); band=((yy//dy)%2)*2-1
best2=None
for ph in range(dy):
  b=(((yy+ph)//dy)%2)*2-1
  prof=(tex*b[:,None]).mean(0)
  amp=np.abs(np.fft.rfft(prof-prof.mean()))
  if best2 is None or amp.max()>best2[0]: best2=(amp.max(),ph,prof)
prof=best2[2]
# fit square wave of period 2*dx along x: phase where centre lies
xs=np.arange(Wd); bestp=None
for ph in range(2*dx):
  sq=np.sign(np.sin(np.pi*(xs+ph)/dx))
  c=(prof*sq).sum()
  if bestp is None or abs(c)>bestp[0]: bestp=(abs(c),ph)
ph=bestp[1]
# boundaries where (x+ph) % dx == 0
bounds=[int(x0+x) for x in xs if (x+ph)%dx==0]
cxl=cx-x0
frac=((cxl+ph)%dx)/dx
res.update({"square_px":int(dx),"row_px":int(dy),'col_boundaries':bounds,'centre_frac_in_square':round(float(frac),3),
 'note':'centre_frac 0.5 = centre front at middle of a square, 0/1 = on a vertical ridge'})
print(json.dumps(res))
