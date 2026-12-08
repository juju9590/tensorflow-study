# 4-2 copy

import torch

x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

y1 = x * w +b
print(y1) #tensor(7., grad_fn=<AddBackward0>)

with torch.no_grad():
    y2 =  x * w +b
print(y2) #tensor(7.)