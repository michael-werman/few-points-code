"""Exact proof, by computer algebra, of the identity Delta = -c1^2 c2^14 c3^2 D between the discriminant Delta of the paper and the D of Rieck's Conjecture 1 (circumradius 1). Takes about 10 minutes."""
import sympy as sp, time
z1,z2,a,b,c=sp.symbols('z1 z2 a b c')   # a,b,c = cos theta_1,2,3
z=[z1,z2,1/(z1*z2)]                      # unit circle, sum of angles 0 (as in Rieck's normalisation)
x=[(w+1/w)/2 for w in z]; y=[(w-1/w)/(2*sp.I) for w in z]; ct=[a,b,c]
# squared sides c_k^2 = |P_i-P_j|^2, circumradius 1
P=[(1,2),(2,0),(0,1)]
c2=[sp.expand((z[i]-z[j])*(1/z[i]-1/z[j])) for i,j in P]
Q=[sp.Matrix([[0,0,0],[0,1,-a],[0,-a,1]]),sp.Matrix([[1,0,-b],[0,0,0],[-b,0,1]]),sp.Matrix([[1,-c,0],[-c,1,0],[0,0,0]])]
s=sp.symbols('s')
C1=c2[1]*Q[0]-c2[0]*Q[1]; C2=c2[1]*Q[2]-c2[2]*Q[1]
t0=time.time()
pol=sp.Poly(sp.together((C1+s*C2).det()).as_numer_denom()[0],s)  # numerator only; denominator handled below
den=sp.together((C1+s*C2).det()).as_numer_denom()[1]
A3,B3,Cc,D3=[sp.together(k/den) for k in pol.all_coeffs()]
Delta=B3**2*Cc**2-4*A3*Cc**3-4*B3**3*D3-27*A3**2*D3**2+18*A3*B3*Cc*D3
S0=1-a*b*c; S=[1-k*k for k in ct]; H=sum(S)-2*S0; xH,yH=sum(x),sum(y)
L=2*(yH*S0+sum((x[i]-1)*y[i]*S[i] for i in range(3))); R=2*((1+xH)*S0-sum((x[i]+1)*x[i]*S[i] for i in range(3))); K=-H-R
DR=(K*K+L*L+12*H*K+9*H*H)**2-4*H*(2*K+3*H)**3
E=sp.together(Delta+c2[0]*c2[1]**7*c2[2]*DR)
num=sp.expand(sp.numer(E))
print('identity holds:',num==0,' time',round(time.time()-t0,1))
assert num==0,'identity fails'
