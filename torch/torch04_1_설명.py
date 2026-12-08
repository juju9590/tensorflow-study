import numpy as np
import torch
import torch.nn as nn          # 신경망 모델 및 손실 함수
import torch.optim as optim    # 최적화 알고리즘


# ==================================================
# 1. 데이터
# ==================================================

# 입력 데이터(x), 정답 데이터(y)
# 현재 데이터의 규칙 : y = x
# 학습 목표 : w는 1, b는 0에 가까워지도록 학습

x = np.array([1, 2, 3])
y = np.array([1, 2, 3])


# --------------------------------------------------
# 텐서 변환 (기존 방식)
# --------------------------------------------------

# NumPy 배열을 PyTorch의 32비트 실수형 텐서로 변환

# x = torch.FloatTensor(x)
# print(x)        # tensor([1., 2., 3.])
# print(x.shape)  # torch.Size([3]) = (3,) : 1차원 벡터
# print(x.size()) # torch.Size([3])


# unsqueeze(1) : 인덱스 1 위치에 크기가 1인 차원 추가
# (3,) → (3, 1)
# 데이터 3개, 입력 특성 1개

# x = torch.FloatTensor(x).unsqueeze(1)
# y = torch.FloatTensor(y).unsqueeze(1)

# print(x)        # tensor([[1.], [2.], [3.]])
# print(x.shape)  # torch.Size([3, 1])
# print(x.size()) # torch.Size([3, 1])


# --------------------------------------------------
# 텐서 변환 (현재 권장 방식)
# --------------------------------------------------

# dtype=torch.float32 : 32비트 실수형 데이터 지정
# unsqueeze(1) : 두 번째 위치에 차원 추가

x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

print(x)
print(y)
print(x.size())
print(y.size())

# 출력 결과
# tensor([[1.],
#         [2.],
#         [3.]])
#
# tensor([[1.],
#         [2.],
#         [3.]])
#
# torch.Size([3, 1])
# torch.Size([3, 1])


# ==================================================
# 2. 모델 구성
# ==================================================

# Keras 방식
# model = Sequential()
# model.add(Dense(1, input_dim=1))
# Dense(출력 특성 수, input_dim=입력 특성 수)


# PyTorch 방식
# nn.Linear(입력 특성 수, 출력 특성 수)
# 선형 함수 : y = wx + b
#
# 입력 : (3, 1)
# 출력 : (3, 1)
#
# 마지막 차원의 크기를 입력 특성 수로 인식
# 3개의 데이터에 동일한 w, b를 적용
#
# 모델 생성 시 w와 b는 기본적으로 임의의 값으로 초기화됨

model = nn.Linear(1, 1)


# ==================================================
# 3. 손실 함수 및 옵티마이저 설정
# ==================================================

# Keras 방식
# model.compile(loss='mse', optimizer='adam')


# PyTorch에서는 손실 함수와 옵티마이저를 별도로 정의
# compile(), fit() 방식 대신 학습 과정을 직접 구현


# MSELoss : Mean Squared Error (평균제곱오차)
# 예측값과 실제값의 차이를 제곱하여 평균 계산
# MSE = Σ(실제값 - 예측값)^2 / 원소 개수

criterion = nn.MSELoss()


# 옵티마이저 : 손실을 줄이는 방향으로 파라미터를 갱신
#
# model.parameters() : 모델의 학습 가능한 파라미터 전달
# 현재 모델에서는 weight(w), bias(b)
#
# lr : learning rate (학습률)
# lr=0.01 : 기울기에 0.01을 곱하여 파라미터 갱신

# optimizer = optim.Adam(model.parameters(), lr=0.01)

optimizer = optim.SGD(model.parameters(), lr=0.01)


# ==================================================
# 4. 학습 함수 정의
# ==================================================

# train() : 한 번의 학습 과정을 수행하는 사용자 정의 함수
#
# model     : 학습할 모델
# criterion : 손실 함수
# optimizer : 최적화 알고리즘
# x         : 입력 데이터
# y         : 정답 데이터

def train(model, criterion, optimizer, x, y):

    # ----------------------------------------------
    # ① 이전 기울기 초기화
    # ----------------------------------------------

    # PyTorch는 기본적으로 gradient를 누적함
    # 이전 학습에서 계산한 기울기가 누적되지 않도록 초기화
    # 가중치(w), 편향(b)을 초기화하는 것이 아님

    optimizer.zero_grad()


    # ----------------------------------------------
    # ② 순전파 (Forward Propagation)
    # ----------------------------------------------

    # 입력 데이터를 모델에 전달하여 예측값 계산
    # hypothesis : 가설 함수의 계산 결과(예측값)
    # hypothesis = wx + b

    hypothesis = model(x)


    # ----------------------------------------------
    # ③ 손실 계산 (Loss Calculation)
    # ----------------------------------------------

    # 모델의 예측값과 실제 정답값을 비교
    # MSE = Σ(y - hypothesis)^2 / n
    # 현재 예제에서 n은 전체 원소 개수인 3

    loss = criterion(hypothesis, y)


    # ----------------------------------------------
    # ④ 역전파 (Backward Propagation)
    # ----------------------------------------------

    # 손실 함수에 대해 각 파라미터의 기울기를 계산
    #
    # w의 기울기 : ∂Loss / ∂w
    # b의 기울기 : ∂Loss / ∂b
    #
    # 계산된 기울기는 각 파라미터의 .grad에 저장됨
    # 아직 w와 b를 갱신하지는 않음

    loss.backward()


    # ----------------------------------------------
    # ⑤ 파라미터 갱신 (Parameter Update)
    # ----------------------------------------------

    # SGD의 기본 파라미터 갱신 공식
    #
    # w = w - lr * (∂Loss / ∂w)
    # b = b - lr * (∂Loss / ∂b)
    #
    # backward()에서 계산한 기울기를 이용하여
    # 가중치와 편향을 실제로 갱신

    optimizer.step()


    # ----------------------------------------------
    # ⑥ 손실값 반환
    # ----------------------------------------------

    # loss는 원소가 1개인 Tensor
    # .item() : 원소가 하나인 텐서에서 Python 숫자 추출
    # 현재 loss의 경우 float형으로 반환
    #
    # 반환하는 loss는 현재 파라미터 갱신 전의 손실값

    return loss.item()


# ==================================================
# 5. 반복 학습
# ==================================================

# Epoch : 전체 학습 데이터를 한 번 학습하는 단위
# 현재 코드는 전체 데이터를 한 번에 학습하므로
# 1 Epoch마다 파라미터를 한 번 갱신함

epochs = 100

# range(1, 101) : 1부터 100까지 반복
# train() 함수를 총 100번 실행

for epoch in range(1, epochs + 1):

    loss = train(model, criterion, optimizer, x, y)

    # format() : 문자열 안에 변수의 값을 삽입
    # 현재 Epoch 번호와 손실값 출력

    print('epoch:{}, loss:{}'.format(epoch, loss))