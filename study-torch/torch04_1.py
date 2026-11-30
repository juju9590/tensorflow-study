import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#1. 데이터
x = np.array([1,2,3])
y = np.array([1,2,3])

# x = torch.FloatTensor(x)
# print(x) #tensor([1., 2., 3.])
# print(x.shape) #torch.Size([3]) = (3,) 벡터
# print(x.size()) #torch.Size([3])


##########################
# x = torch.FloatTensor(x) #PyTorch에서 연산할 수 있는 **32비트 실수형 텐서(float32)**로 변환하는 과정


# x = torch.FloatTensor(x).unsqueeze(1) #unsqueeze(1) : 차원 추가
# print(x) #tensor([[1.], [2.],[3.]])
# print(x.shape) #torch.Size([3, 1])
# print(x.size()) #torch.Size([3, 1])

# y = torch.FloatTensor(y).unsqueeze(1)
# print(y.size()) #torch.Size([3, 1])

# 요즘 버전
x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
print(x)
print(y)
print(x.size())
print(y.size())

# tensor([1., 2., 3.])
# tensor([1., 2., 3.])
# torch.Size([3])
# torch.Size([3])

#2. 모델 구성
# model = Sequential()
# model.add(Dense(1, input_dim=1)) #아웃풋, 인풋

model = nn.Linear(1, 1) #인풋, 아웃풋 (행무시 열우선  = x, y의 열의 갯수)


#3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')

criterion = nn.MSELoss() #loss='mse'
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)


def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

# 순전파 (y = wx + b)
    hypothesis = model(x)
    loss = criterion(hypothesis, y)   #loss=mse() == 시그마(y-hypothesis)^2/n

# 역전파 (w = w- lr*(기울기=미분Loss/weight))
    loss.backward() # 기울기(gradient)값까지만 계산

    optimizer.step() # 가중치 갱신

    return loss.item() #.item()붙이면 수치만 나온다

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print('epoch:{}, loss:{}'.format(epoch, loss))

 






