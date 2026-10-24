import numpy as np
from scipy.stats import pearsonr
def icc(a,b):
 x=np.column_stack([a,b]);n=len(a);gm=x.mean();row=x.mean(1);col=x.mean(0);msr=2*((row-gm)**2).sum()/(n-1);mse=((x-row[:,None]-col[None,:]+gm)**2).sum()/(n-1);msc=((col-gm)**2).sum();return (msr-mse)/(msr+mse+2*(msc-mse)/n)
def ccc(a,b):
 return 2*np.cov(a,b,ddof=1)[0,1]/(np.var(a,ddof=1)+np.var(b,ddof=1)+(np.mean(a)-np.mean(b))**2)
def test_textbook():
 a=np.array([1.,2,3,4]);b=np.array([1.1,1.9,3.2,3.8]); assert np.isclose(icc(a,b),0.992,atol=.01); assert np.isclose(ccc(a,b),.992,atol=.01)
def test_ratio_log():
 a=np.array([1.,2.,4.]);b=2*a; assert np.isclose(np.mean(np.log(b)-np.log(a)),np.log(2))
def test_p40_rule():
 a=np.array([1.,2.,3.,4.,5.]); assert int(np.percentile(a,40))==2
