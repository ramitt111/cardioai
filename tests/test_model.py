import torch
from model import CardioLensCNN1D

def test_shape_and_gradients():
    m=CardioLensCNN1D().eval()
    x=torch.zeros(1,12,1000,requires_grad=True)
    y=m(x)
    assert y.shape==(1,5)
    assert torch.isfinite(y).all()
    g=torch.autograd.grad(y[0,0],x)[0]
    assert g.shape==x.shape and torch.isfinite(g).all()
