# 7 copy




import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available() # 대문자 = 상수
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 DEVICE : ', DEVICE )
# torch : 2.15.0+cu132 사용 DEVICE :  cuda

#1. 데이터
#1. 데이터
x = np.array([range(10), range(21,31), range(201, 211)]).T
y = np.array([[1,2,3,4,5,6,7,8,9,10],
              [10,9,8,7,6,5,4,3,2,1]]
              ).transpose()
result = torch.FloatTensor([10, 30, 210]).unsqueeze(0).to(DEVICE)

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

### standard Scaling 
x_mean = torch.mean(x, dim=0) # 평균
x_std = torch.std(x, dim=0, correction=0) # 표준편차
x = (x - x_mean)/x_std 

result = (result - x_mean)/x_std 
###

#2. 모델 구성
model = nn.Linear(3, 2).to(DEVICE)  # 단층

# model = nn.Sequential( # 다층구성
#     nn.Linear(3,10),
#     nn.Linear(10,8),
#     nn.Linear(8,5),
#     nn.Linear(5,3),
#     nn.Linear(3,2),
# ).to(DEVICE)


#3. 컴파일, 훈련
criterion = nn.MSELoss() #loss='mse'
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    model.train() # 훈련모드 (디폴트) 
    optimizer.zero_grad() #기울기 초기화

# 순전파 (y = wx + b)
    hypothesis = model(x)  # hypothesis=y_pred
    loss = criterion(hypothesis, y)   #loss=mse() == 시그마(y-hypothesis)^2/n

# 역전파 (w = w- lr*(기울기=미분 
# Loss/weight))
    loss.backward() # 기울기(gradient)값까지만 계산
    optimizer.step() # 가중치(w) 갱신

    return loss.item() #.item()붙이면 수치만 나온다


epochs = 1000
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print('epoch:{}, loss:{}'.format(epoch, loss)) #verbose

#4. 평가, 예측
def evaluate(model, criterion, x, y):  
    model.eval() # 평가 모드 

    with torch.no_grad(): # w갱신 제어
        y_predcit = model(x)
        loss2 = criterion(y, y_predcit)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print('최종 loss :', last_loss)

#[[10, 30, 210]]

result = model(result)

# result = model(torch.Tensor([[10, 30, 210]]).to(DEVICE))
# result = (result - x_mean)/x_std 

print('[10, 30, 210]의 예측값 : ', result)
print('[10, 30, 210]의 예측값 : ', result.tolist())


# 최종 loss : 5.582870699072373e-08
# [10, 30, 210]의 예측값 :  tensor([[10.2998,  0.7166]], device='cuda:0', grad_fn=<AddmmBackward0>)
# [10, 30, 210]의 예측값 :  [[10.299816131591797, 0.716646671295166]]






