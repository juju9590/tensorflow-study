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
x = torch.tensor(x, dtype=torch.float32).unsqueeze(1) # 데이터를 토치 버전으로 바꾸고 행렬형태로 줘야 하기 때문에 .unsqueeze(1) 붙임
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
# print(x)
# print(y)
# print(x.size())
# print(y.size())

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
optimizer = optim.SGD(model.parameters(), lr=0.01) #model.parameters() = 그라디언트(기울기)에 들어가는 값을 자동으로 계산해준다


def train(model, criterion, optimizer, x, y): # 모델을 준비하고 순전파에서 쓸 loss 역전파에서 쓸 optimizer 그리고 데이터 준비
    # model.train() # 훈련모드 (디폴트) 
    optimizer.zero_grad() # 기울기 초기화 #그라디언트 누적 방지

# 순전파 (y = wx + b)
    hypothesis = model(x)  # hypothesis=가설은 = y_pred 
    loss = criterion(hypothesis, y)   #loss=mse() == 시그마(y-hypothesis)^2/n

# 역전파 (w = w- lr*(기울기=미분Loss/weight))
    loss.backward() # 기울기(gradient)값까지만 계산
    optimizer.step() # 가중치(w) 갱신

    return loss.item() #.item()붙이면 수치만 나온다 = loss만 리턴하면 수치와 그라디언트까지 나옴, 그래서 .item()을 붙이면 수치만 나옴

### def는 1번 돌아가면 1 epochs 훈련 한 것

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print('epoch:{}, loss:{}'.format(epoch, loss)) # verbose로 출력

#4. 평가, 예측 (한번만 추론하겠다 = 순전파)
# loss = model.evaluate(x,y)

def evaluate(model, criterion, x, y):  # optimizer없는이유 : 갱신이 필요 없기 때문에
    model.eval() # 평가 모드 (= dropout과 batchnorm 제외한 걸 채워서 돌려라), 꼭 넣어줘야 함

    with torch.no_grad(): #혹시라도 가중치 갱신되면 안되기 때문에 
        y_predcit = model(x)
        loss2 = criterion(y, y_predcit)

    return loss2.item()

loss2 = evaluate(model, criterion, x, y)
print('최종 loss :', loss2)

result = model(torch.Tensor([[4]]))
print('4의 예측값 : ', result)
print('4의 예측값 : ', result.item())

# epochs = 800
# optimizer = optim.Adam(model.parameters(), lr=0.01)

# 최종 loss : 3.920301236415291e-11
# 4의 예측값 :  tensor([[4.0000]], grad_fn=<AddmmBackward0>)
# 4의 예측값 :  3.9999871253967285




