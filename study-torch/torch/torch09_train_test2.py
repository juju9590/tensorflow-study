# keras 9-3 copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split

# 0. GPU 사용 환경 설정
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

x_train, x_test, y_train, y_test = train_test_split(
    x, y, 
    train_size=0.7, 
    # test_size=0.3, 
    shuffle=True, # 디폴트 섞는다.
    random_state=999, #랜덤맛집(tip!!!)
)

print("x_train : ", x_train)
print("x_test : ", x_test)
print("y_train : ", y_train)
print("y_test : ", y_test)

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)

x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)

# 자료형 및 차원 확인
print('x_train :', type(x_train), x_train.shape)
print('y_train :', type(y_train), y_train.shape)
print('x_test  :', type(x_test), x_test.shape)
print('y_test  :', type(y_test), y_test.shape)

#2. 모델구성
model = nn.Linear(1, 1).to(DEVICE)

# model = nn.Sequential( # 다층구성
#     nn.Linear(1,10),
#     nn.Linear(10,8),
#     nn.Linear(8,5),
#     nn.Linear(5,3),
#     nn.Linear(3,3),
# ).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):

    model.train()
    optimizer.zero_grad()

    # 순전파 : 예측값 계산 및 계산 그래프 생성 (hypothesis = wx + b)
    hypothesis = model(x)
    # 손실 계산 (MSE = Σ(실제값 - 예측값)^2 / n)
    loss = criterion(hypothesis, y)

    # 역전파 (계산 그래프를 역추적하여 w, b의 기울기 계산)
    # 계산된 기울기는 각 파라미터의 .grad에 저장
    loss.backward()
    # 파라미터 갱신 (w = w - lr * gradient, b = b - lr * gradient)
    optimizer.step()
        
    return loss.item() # 원소가 하나인 Tensor를 Python 숫자로 변환

epochs = 800
for epoch in range(1, epochs + 1):
    # 중요 : 전체 x, y가 아닌 학습 데이터 전달
    loss = train(
        model, criterion, optimizer, x_train, y_train
    )
    print('epoch:{}, loss:{}'.format(epoch, loss)) # verbose 역할

# 4. 평가, 예측
def evaluate(model, criterion, x, y):

    # 평가 모드
    # Dropout, BatchNorm 등의 동작을 평가용으로 변경
    model.eval()

    # 기울기 추적 및 계산 그래프 생성 비활성화
    with torch.no_grad():

        # 테스트 데이터 예측
        y_predict = model(x)

        # 실제 정답과 예측값을 비교
        loss2 = criterion(y_predict, y)

    return loss2.item()

# 중요 : 테스트 데이터로 최종 평가
loss2 = evaluate(model, criterion, x_test, y_test)

print('최종 Train loss :', loss)
print('최종 Test loss :', loss2)

model.eval()

with torch.no_grad():

    # 입력 데이터 x_test를 모델에 전달
    result = model(x_test)


# 실제 정답 확인
print('실제 정답 :', y_test.squeeze(1).tolist())

# 모델 예측값 확인
print('예측값 Tensor :', result)

print('예측값 :',
      result.squeeze(1).tolist())



# 최종 Train loss : 5.518997204490006e-05
# 최종 Test loss : 3.0830509786028415e-05
# 실제 정답 : [7.0, 3.0, 9.0]
# 예측값 Tensor : tensor([[7.0005],
#         [2.9917],
#         [9.0048]], device='cuda:0')
# 예측값 : [7.0004682540893555, 2.9917075634002686, 9.00484848022461]


