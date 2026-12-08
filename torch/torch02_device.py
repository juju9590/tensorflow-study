# import torch

# a = torch.tensor([1.,2.,3.]) #(3,) 벡터
# b = torch.tensor([4.,5.,6.]) #부동소수점 연산으로 .붙임

# c = a+b
# print(a) #tensor([1., 2., 3.])
# print(b) #tensor([4., 5., 6.])
# print(c) #tensor([5., 7., 9.])
# print(c.device) #cpu = 디폴트

################################################
################################################
import torch

a = torch.tensor([1.,2.,3.]).cuda() # .cuda()를 꼭 붙여줘야 GPU 연산을 함
b = torch.tensor([4.,5.,6.]).cuda()

c = a+b
print(a) #tensor([1., 2., 3.], device='cuda:0')
print(b) #tensor([4., 5., 6.], device='cuda:0')
print(c) #tensor([5., 7., 9.], device='cuda:0')
print(c.device) #cuda:0

