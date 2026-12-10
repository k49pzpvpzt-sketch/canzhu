import numpy as np,sys,math
from PIL import Image,ImageDraw,ImageFilter
SS=2
C=256
RM=112
W=C*SS
CEN=W/2
yy,xx=np.mgrid[0:W,0:W].astype(np.float32)
DX=(xx-CEN)/(RM*SS)
DY=(yy-CEN)/(RM*SS)
RN=np.sqrt(DX*DX+DY*DY)
TH=(np.arctan2(DY,DX)+np.pi)/(2*np.pi)
_er=RN*RM/(C/2)
EDGE=np.clip((1.-_er)/.12,0,1)**1.5
_grids={}
def vnoise(u,v,gx,gy,seed):
	D=gx;B=gy;F=D,B,seed
	if F not in _grids:_grids[F]=np.random.default_rng(seed).random((B+2,D)).astype(np.float32)
	E=_grids[F];I=u*D;J=np.clip(v*B,0,B);G=np.floor(I).astype(np.int64);H=np.floor(J).astype(np.int64);A=I-G;C=J-H;A=A*A*(3-2*A);C=C*C*(3-2*C);K=G%D;L=(G+1)%D;M=np.clip(H,0,B+1);N=np.clip(H+1,0,B+1);O=E[M,K]*(1-A)+E[M,L]*A;P=E[N,K]*(1-A)+E[N,L]*A;return O*(1-C)+P*C
def fbm(u,v,gx,gy,seed,oct=4):
	A,B,D=0,1,0
	for C in range(oct):A=A+B*vnoise(u,v,gx*2**C,gy*2**C,seed+C);D+=B;B*=.5
	return A/D
class Canvas:
	def __init__(A):A.rgb=np.zeros((W,W,3),np.float32);A.a=np.zeros((W,W),np.float32)
	def over(B,col,a):
		A=col;a=np.clip(a,0,1);A=np.asarray(A,np.float32)
		if A.ndim==1:A=A[None,None,:]
		B.rgb=A*a[...,None]+B.rgb*(1-a[...,None]);B.a=a+B.a*(1-a)
	def add(A,col,a):
		B=col;a=np.clip(a,0,1);B=np.asarray(B,np.float32)
		if B.ndim==1:B=B[None,None,:]
		A.rgb=A.rgb+B*a[...,None];A.a=np.clip(A.a+a*.85,0,1);A.rgb=np.minimum(A.rgb,255*A.a[...,None]+.001)
	def image(D):A=np.clip(D.a,0,1)*EDGE;F=np.where(A[...,None]>.0001,D.rgb/np.maximum(A[...,None],.0001),0);G=[np.clip(F[...,B],0,255)*A for B in range(3)]+[A*255];E=[np.asarray(Image.fromarray(A.astype(np.float32),'F').resize((C,C),Image.LANCZOS))for A in G];B=np.clip(E[3],0,255);H=np.dstack([np.where(B>.5,A*255/np.maximum(B,.001),0)for A in E[:3]]+[B]);return Image.fromarray(np.clip(H,0,255).astype(np.uint8),'RGBA')
def gauss(x,w):return np.exp(-(x/w)**2)
def ease(q,p=2.2):return 1-(1-q)**p
def ramp(t,stops):
	C=stops;t=np.clip(t,0,1);A=np.zeros(t.shape+(3,),np.float32)
	for((B,F),(D,G))in zip(C[:-1],C[1:]):H=(t>=B)&(t<=D);E=((t-B)/max(D-B,1e-06))[...,None];A=np.where(H[...,None],np.array(F,np.float32)*(1-E)+np.array(G,np.float32)*E,A)
	return A
def strokes_layer(draw_fn,blur=0):
	A=Image.new('L',(W,W),0);B=ImageDraw.Draw(A);draw_fn(B)
	if blur:A=A.filter(ImageFilter.GaussianBlur(blur*SS))
	return np.asarray(A).astype(np.float32)/255
def P(rn,th):A=th*2*math.pi;return CEN+math.cos(A)*rn*RM*SS,CEN+math.sin(A)*rn*RM*SS
def holy(q):
	A=Canvas();F=np.random.default_rng(100);B=.12+.88*ease(q,2.4);C=(1-q)**1.1;A.add((255,236,170),gauss(np.maximum(RN-B*.2,0),B*.6+.001)*.32*C**2*(RN<B*1.02));D=14;K=F.random(D);L=.55+.45*F.random(D);M=.01+.012*F.random(D);G=np.zeros_like(RN)
	for E in range(D):N=(E+K[E]*.6)/D;O=np.abs((TH-N+.5)%1-.5);G=np.maximum(G,L[E]*gauss(O,M[E]*(1+.6*q)))
	Q=B*(1.05+.25*q);R=np.clip(1-RN/Q,0,1)**.7*np.clip(RN/.05,0,1);A.add((255,236,170),G*R*.8*np.clip(1-q*1.8,0,1)**1.5);I=fbm(TH,RN*.6,10,3,3);H=.05+.1*q;S=gauss(RN-B,H)*(.65+.55*I);A.add((255,205,110),S*1.*C);A.add((255,252,230),gauss(RN-(B-H*.45),H*.35)*.9*C*(.6+.6*I));A.add((255,214,130),gauss(RN-B*1.02,.07)*.3*C);A.add((255,255,240),gauss(RN,.1+.15*q)*np.clip(1-q*2.5,0,1)**2*1.4)
	def J(d):
		E=np.random.default_rng(7)
		for J in range(26):
			F=E.random();G=.5+.6*E.random();H=E.random();I=B*G+.05*q;A=(2.5+5*E.random())*SS*(1-abs(q-H*.8))
			if A<=.5:continue
			C,D=P(I,F);d.line([(C-A*2.2,D),(C+A*2.2,D)],fill=255,width=max(1,int(SS)));d.line([(C,D-A*2.2),(C,D+A*2.2)],fill=255,width=max(1,int(SS)));d.ellipse([C-A*.5,D-A*.5,C+A*.5,D+A*.5],fill=255)
	T=strokes_layer(J);U=strokes_layer(J,3);A.add((255,220,140),U*.9*C);A.add((255,255,245),T*C);return A
def bolt(rng,a,b,rough,depth=5):
	A=[a,b]
	for K in range(depth):
		E=[A[0]]
		for(C,B)in zip(A[:-1],A[1:]):I,J=(C[0]+B[0])/2,(C[1]+B[1])/2;F,G=B[0]-C[0],B[1]-C[1];D=math.hypot(F,G)+1e-06;H=(rng.random()-.5)*rough*D;E+=[(I-G/D*H,J+F/D*H),B]
		A=E
	return A
def electric(q,fi):
	B=Canvas();A=np.random.default_rng(300+fi);D=.15+.85*ease(q,2.);C=(1-q)**.8;V=fbm(TH,RN,12,3,31+fi);B.add((120,200,255),gauss(RN-D,.018)*(.3+.7*V)*.55*C);B.add((190,235,255),gauss(RN,.1+.1*q)*np.clip(1-q*2.5,0,1)**2);N,O,H=[],[],[];I=22;Q=A.random()
	for J in range(I):
		if A.random()<.2+.4*q:continue
		W,X=Q+J/I,Q+(J+1)/I;K=P(D*(1+(A.random()-.5)*.08),W);L=P(D*(1+(A.random()-.5)*.08),X);N.append(bolt(A,K,L,.55,4))
	Y=7
	for J in range(Y):
		if A.random()<q*.5:continue
		R=A.random();K=P(.04,R);L=P(D*(.95+.15*A.random()),R+(A.random()-.5)*.05);G=bolt(A,K,L,.42,5);O.append(G)
		for h in range(2):Z=int(A.integers(len(G)//3,len(G)-2));E=G[Z];S=math.atan2(E[1]-CEN,E[0]-CEN)+(A.random()-.5)*1.6;T=(20+40*A.random())*SS;H.append(bolt(A,E,(E[0]+math.cos(S)*T,E[1]+math.sin(S)*T),.6,3))
	def F(width,which):
		def A(d):
			for A in which:d.line(A,fill=255,width=max(1,int(width*SS)),joint='curve')
		return A
	M=N+O;a=strokes_layer(F(7,M),6);b=strokes_layer(F(3.2,M),1.2);c=strokes_layer(F(1.4,M));d=strokes_layer(F(4,H),3);e=strokes_layer(F(1.,H));B.add((40,120,255),a*.85*C);B.add((40,120,255),d*.6*C);B.add((120,205,255),b*C);B.add((150,220,255),e*C);B.add((245,252,255),c*C)
	def U(d):
		A=np.random.default_rng(900+fi)
		for I in range(30):B=A.random();C=D*(.9+.35*A.random());E,F=P(C,B);G,H=P(C+.06,B);d.line([(E,F),(G,H)],fill=255,width=max(1,int(1.2*SS)))
	f=strokes_layer(U);g=strokes_layer(U,2);B.add((90,180,255),g*.8*C);B.add((230,248,255),f*C);return B
def dust(q):
	B=Canvas();D=.18+.82*ease(q,2.6);J=(1-q)**1.1
	def R(d):
		A=np.random.default_rng(55)
		for G in range(10):B=A.random();C=D*(.35+.45*A.random());E=.06+.06*A.random();F=[P(C*(1+.25*A),B+E*A)for A in np.linspace(0,1,14)];d.line(F,fill=255,width=max(1,int(2.2*SS)),joint='curve')
	S=strokes_layer(R,.6);B.over((236,230,255),S*.55*J);A=np.random.default_rng(21);K=16;C=np.zeros_like(RN);E=np.zeros_like(RN);e=np.zeros_like(RN)
	for T in range(K):
		U=(T+A.random()*.5)/K;L=D*(.96+.1*A.random());F=(.1+.06*A.random())*(.55+.6*ease(q,1.5))
		for f in range(6):V=(A.random()-.5)*F*1.5/max(L,.2)/(2*math.pi);W=(A.random()-.5)*F*.9;X,Y=P(L+W,U+V);Z=(X-CEN)/(RM*SS);a=(Y-CEN)/(RM*SS);M=F*(.6+.5*A.random());N=(DX-Z)/M;O=(DY-a)/M;G=np.sqrt(N**2+O**2);H=G<1;I=np.sqrt(np.clip(1-G**2,0,1));Q=np.clip(-.4*N-.6*O+.7*I,0,1);C=np.where(H,np.maximum(C,Q*0+Q),C);E=np.maximum(E,np.clip((1-G)*6,0,1))
	I=fbm(TH,RN*.8,16,6,77);b=np.clip((I-q*.75)*5+.5,0,1);c=ramp(C,[(0,(122,108,170)),(.45,(186,174,226)),(1,(252,248,255))]);B.over(c,E*b*(1-q)**.7)
	def d(d):
		B=np.random.default_rng(66)
		for H in range(40):F=B.random();G=D*(.7+.6*B.random());C,E=P(G,F);A=(1+2*B.random())*SS;d.ellipse([C-A,E-A,C+A,E+A],fill=255)
	H=strokes_layer(d,.5);B.over((220,212,245),H*.7*J);return B
def fire(q,ev,fi):
	A=Canvas();C=.2+.8*ease(q,2.);E=(1-q)**.7;B=.07+.06*q;J=fbm(TH+.013*fi,RN*.9-q*.6,26,2,401,4);G=fbm(TH+.3,RN*1.6-q,40,6,451,4);K=fbm(TH+.7,RN,9,3,481,3);L=np.clip((J-.35)*2.2,0,1)**1.6;M=C+B*(.2+3.2*L);N=C-B*(1.+1.2*G)-.35*(1-q)**2;F=np.clip((M-RN)/(B*.8),0,1)**.8*np.clip((RN-N)/(B*1.2),0,1);F=F*(.45+.75*G)*(.75+.5*K);O=np.clip(F*(1.25-.9*q),0,1)
	if ev:D=[(0,(60,8,6)),(.3,(170,24,10)),(.6,(255,74,30)),(.85,(255,170,80)),(1,(255,246,210))];H=50,26,24
	else:D=[(0,(70,22,8)),(.3,(190,70,14)),(.6,(255,150,40)),(.85,(255,214,110)),(1,(255,250,225))];H=52,40,34
	Q=fbm(TH+.5,RN*1.5,12,4,470,4);R=gauss(RN-(C-B*.5),B*2.)*np.clip(Q*1.8-.45,0,1)*q**.5*(1-q)**.5*.9;A.over(H,R);S=ramp(O,D);T=np.clip(F*1.6,0,1)*E;A.over(S,T);A.add(D[2][1],gauss(RN-C,B*1.2)*.25*E);A.add((255,240,200),gauss(RN,.15+.25*q)*np.clip(1-q*2.8,0,1)**2*1.5)
	def I(d):
		A=np.random.default_rng(600)
		for J in range(36):B=A.random();E=.9+.5*A.random();D=C*E+.05;F,G=P(D,B);H,I=P(D-.05-.05*A.random(),B);d.line([(H,I),(F,G)],fill=255,width=max(1,int((1+1.5*A.random())*SS)))
	U=strokes_layer(I);V=strokes_layer(I,2);A.add(D[2][1],V*.8*E);A.add(D[3][1],U*E);return A
EFFECTS={'fx_holy':dict(n=8,fn=lambda q,i:holy(q)),'fx_shock':dict(n=8,fn=lambda q,i:electric(q,i)),'fx_dust':dict(n=8,fn=lambda q,i:dust(q)),'fx_nova':dict(n=10,fn=lambda q,i:fire(q,False,i)),'fx_nova_ev':dict(n=10,fn=lambda q,i:fire(q,True,i))}
if __name__=='__main__':
	out=sys.argv[1];only=sys.argv[2:]or list(EFFECTS)
	for name in only:
		e=EFFECTS[name];n=e['n'];sheet=Image.new('RGBA',(C*n,C),(0,0,0,0))
		for i in range(n):q=(i+.5)/n;sheet.paste(e['fn'](q,i).image(),(i*C,0))
		sheet.save(f"{out}/{name}.png");sheet.save(f"{out}/{name}.webp",'WEBP',quality=66,alpha_quality=65,method=6);print(name,'done')
