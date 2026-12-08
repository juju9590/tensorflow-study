import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ==================================================
# 0. GPU 사용 환경 설정
# ==================================================

# 대문자 변수명 : 상수를 의미하는 파이썬의 작성 관례
# 실제로 변수 변경을 금지하는 것은 아님
USE_CUDA = torch.cuda.is_available()

# GPU 사용 가능하면 CUDA, 아니면 CPU 사용
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

print('torch :', torch.__version__,
      '사용 DEVICE :', DEVICE)


# ==================================================
# 1. 데이터
# ==================================================

# 전체 데이터
# 데이터의 규칙 : y = x
# 학습 목표 : w = 1, b = 0에 가까워지도록 학습

x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])


# Train : Test = 70 : 30 분리
# 학습 데이터 7개, 테스트 데이터 3개

x_train = np.array([1,2,3,4,5,6,7])
y_train = np.array([1,2,3,4,5,6,7])

x_test = np.array([8,9,10])
y_test = np.array([8,9,10])


# --------------------------------------------------
# Tensor 변환 및 연산 장치 이동
# --------------------------------------------------

# FloatTensor : float32 실수형 Tensor 변환
# unsqueeze(1) : 인덱스 1에 차원 추가
# .to(DEVICE) : 지정된 GPU 또는 CPU로 이동

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)

x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)


# 자료형 및 차원 확인
print('x_train :', type(x_train), x_train.shape)
print('y_train :', type(y_train), y_train.shape)
print('x_test  :', type(x_test), x_test.shape)
print('y_test  :', type(y_test), y_test.shape)

# x_train : Tensor, (7, 1)
# y_train : Tensor, (7, 1)
# x_test  : Tensor, (3, 1)
# y_test  : Tensor, (3, 1)


# --------------------------------------------------
# Standard Scaling (선택 사항)
# --------------------------------------------------

# 학습 데이터에서만 평균과 표준편차 계산
# 테스트 데이터에도 학습 데이터의 기준을 적용

# x_train_mean = torch.mean(x_train, dim=0)
# x_train_std = torch.std(x_train, dim=0, correction=0)

# x_train = (x_train - x_train_mean) / x_train_std
# x_test = (x_test - x_train_mean) / x_train_std


# ==================================================
# 2. 모델 구성
# ==================================================

# nn.Linear(입력 특성 수, 출력 특성 수)
# 입력 특성 1개, 출력 특성 1개
# y = wx + b

model = nn.Linear(1, 1).to(DEVICE)


# ==================================================
# 3. 컴파일, 훈련
# ==================================================

# MSE : 평균제곱오차
# 실제값과 예측값의 차이를 제곱하여 평균 계산

criterion = nn.MSELoss()


# SGD : Stochastic Gradient Descent
# 확률적 경사하강법
# model.parameters() : 갱신할 모델의 파라미터 전달
# lr=0.01 : 학습률

# optimizer = optim.Adam(model.parameters(), lr=0.01)

optimizer = optim.SGD(model.parameters(), lr=0.01)


# --------------------------------------------------
# 학습 함수 정의
# --------------------------------------------------

def train(model, criterion, optimizer, x, y):

    # 훈련 모드 설정
    model.train()

    # 이전 학습에서 계산한 기울기 초기화
    optimizer.zero_grad()

    # 순전파 : 예측값 계산 및 계산 그래프 생성
    # hypothesis = wx + b
    hypothesis = model(x)

    # 손실 계산
    # MSE = Σ(실제값 - 예측값)^2 / n
    loss = criterion(hypothesis, y)

    # 역전파
    # 계산 그래프를 역추적하여 w, b의 기울기 계산
    # 계산된 기울기는 각 파라미터의 .grad에 저장
    loss.backward()

    # 파라미터 갱신
    # w = w - lr * gradient
    # b = b - lr * gradient
    optimizer.step()

    # 원소가 하나인 Tensor를 Python 숫자로 변환
    return loss.item()


# --------------------------------------------------
# 반복 학습
# --------------------------------------------------

# 현재는 전체 학습 데이터 7개를 한 번에 학습
# train() 함수 1회 실행 = 1 Epoch

epochs = 800

for epoch in range(1, epochs + 1):

    # 중요 : 전체 x, y가 아닌 학습 데이터 전달
    loss = train(
        model, criterion, optimizer, x_train, y_train
    )

    print('epoch:{}, loss:{}'.format(epoch, loss))


# ==================================================
# 4. 평가, 예측
# ==================================================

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


# ==================================================
# 5. 예측
# ==================================================

model.eval()

with torch.no_grad():

    # 입력 데이터 x_test를 모델에 전달
    result = model(x_test)


# 실제 정답 확인
print('실제 정답 :', y_test.squeeze(1).tolist())

# 모델 예측값 확인
print('예측값 Tensor :', result)

# (3, 1) → (3,) → Python 리스트
print('[8, 9, 10]의 예측값 :',
      result.squeeze(1).tolist())


# ==================================================
# 6. 학습된 파라미터 확인 (추가)
# ==================================================

print('가중치 w :', model.weight.item())
print('편향 b :', model.bias.item())