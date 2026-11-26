"""Pointwise equilibrium/stability check; no extended continuation or basin calculation."""
import numpy as np
from scipy.optimize import brentq
from scipy.optimize._numdiff import approx_derivative
beta,gamma=4.203672,3.70
def eq(x):
    l=.2+1.5*x; a=.4/(.5+.2*l)
    y=(.01+1.2*x*x/(.09+x*x))/(.1+.05*x+.2*l/(.5+l))
    return np.array([x,y,a,l])
def rhs(u):
    x,y,a,l=u
    return np.array([x*(1-x+beta*l/(1+l)-gamma*a/(1+a)-1.5*(1+a/(.5+a))*y/(1+x+y)),.01+1.2*x*x/(.09+x*x)-.1*y-.05*x*y-.2*l*y/(.5+l),.4-.5*a-.2*l*a,.1+.75*x-.5*l])
def psi(x): return rhs(eq(x))[0]/x
z=np.r_[np.geomspace(1e-9,.01,1000),np.linspace(.01,1+beta,10000)]
roots=[0.]+[brentq(psi,a,b) for a,b in zip(z[:-1],z[1:]) if psi(a)*psi(b)<0]
for x in roots:
    eig=np.linalg.eigvals(approx_derivative(rhs,eq(x)))
    print(f'x={x:.8f}', 'eigenvalues=',eig, 'stable=',np.max(eig.real)<0)
