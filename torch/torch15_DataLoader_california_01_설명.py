
# torch14_00 copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn          # 신경망 구성 및 손실함수
import torch.optim as optim    # 가중치를 갱신하는 옵티마이저
import random

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score


# import warnings
# warnings.filterwarnings("ignore")  # 경고 메시지 무시


########## 0. 랜덤 고정 ##########

# 실행할 때마다 랜덤하게 달라지는 결과를 최대한 동일하게 유지
SEED = 33333

random.seed(SEED)             # 파이썬 랜덤 고정
np.random.seed(SEED)          # 넘파이 랜덤 고정
torch.manual_seed(SEED)       # PyTorch 랜덤 고정
torch.cuda.manual_seed(SEED)  # GPU 랜덤 고정


########## GPU 사용 여부 확인 ##########

# CUDA를 사용할 수 있으면 True, 없으면 False
USE_CUDA = torch.cuda.is_available()

# GPU 사용이 가능하면 cuda, 불가능하면 cpu 사용
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

print('torch', torch.__version__, '사용 device :', DEVICE)


########## 1. 데이터 ##########

# 캘리포니아 주택 가격 데이터 불러오기
datasets = fetch_california_housing()

x = datasets.data      # 입력 데이터 (주택 가격 예측에 필요한 8개 특성)
y = datasets.target    # 정답 데이터 (주택 가격)

# x.shape : (20640, 8)
# y.shape : (20640,)


# 1-1. 데이터를 훈련용 80%, 테스트용 20%로 분리
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.8,       # 훈련 데이터 비율
    shuffle=True,         # 데이터를 무작위로 섞음
    random_state=1235,    # 데이터 분리 결과 고정
    # stratify=y,         # 주로 분류에서 클래스 비율을 유지할 때 사용
)

# x_train.shape : (16512, 8)
# y_train.shape : (16512,)
# x_test.shape  : (4128, 8)
# y_test.shape  : (4128,)


# 1-2. 데이터 스케일링 (표준화)

# 평균이 0, 표준편차가 1이 되도록 변환
scaler = StandardScaler()

# 훈련 데이터의 평균과 표준편차를 계산한 후 변환
x_train = scaler.fit_transform(x_train)

# 훈련 데이터에서 구한 평균과 표준편차를 이용해 변환
# 테스트 데이터로 새로운 평균과 표준편차를 구하면 안 됨
x_test = scaler.transform(x_test)


# 1-3. 넘파이 데이터를 PyTorch 텐서로 변환

# torch.tensor() : 넘파이 배열을 토치 텐서로 변환
# dtype=torch.float32 : 32비트 실수형으로 지정
# .to(DEVICE) : CPU 또는 GPU로 데이터 이동

x_train = torch.tensor(
    x_train, dtype=torch.float32
).to(DEVICE)

x_test = torch.tensor(
    x_test, dtype=torch.float32
).to(DEVICE)


# unsqueeze(1) : 1번 차원에 새로운 차원 추가
# 모델의 출력 형태와 정답 데이터의 형태를 맞추기 위함
# (16512,) -> (16512, 1)
# (4128,)  -> (4128, 1)

y_train = torch.tensor(
    y_train, dtype=torch.float32
).unsqueeze(1).to(DEVICE)

y_test = torch.tensor(
    y_test, dtype=torch.float32
).unsqueeze(1).to(DEVICE)


########## PyTorch 데이터셋 만들기 ##########

from torch.utils.data import TensorDataset  # 입력값과 정답 묶기
from torch.utils.data import DataLoader     # 배치 단위로 데이터 제공


# 1-4. TensorDataset

# x와 y를 한 쌍으로 묶음
# x_train[0]과 y_train[0]을 하나의 데이터로 관리
# 입력값과 정답이 서로 떨어지지 않도록 묶어서 관리

train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

print(len(train_set))  # 16512개 데이터


# 1-5. DataLoader

# batch_size=32 : 데이터를 한 번에 32개씩 꺼냄
# shuffle=True : 매 epoch마다 훈련 데이터 순서를 섞음
# shuffle=False : 테스트 데이터 순서를 유지함

train_loader = DataLoader(
    train_set, batch_size=32, shuffle=True
)

test_loader = DataLoader(
    test_set, batch_size=32, shuffle=False
)

print(len(train_loader))  # 516개 배치

# 훈련 데이터 : 16512개 / 32 = 516개 배치
# 테스트 데이터 : 4128개 / 32 = 129개 배치

# train_loader에서 배치 하나를 꺼낼 경우
# x_batch.shape : (32, 8)
# y_batch.shape : (32, 1)


########## 2. 모델 구성 ##########

# nn.Module을 상속받아서 나만의 신경망 클래스 정의
class Model(nn.Module):

    # 모델을 인스턴스화할 때 실행되는 초기화 함수
    def __init__(self, input_dim, output_dim):

        # 부모 클래스인 nn.Module의 초기화 함수 실행
        # 모델의 레이어와 파라미터 등을 관리할 수 있도록 초기화
        super().__init__()

        # Linear : 완전연결층 (Fully Connected Layer)
        # 입력값에 가중치를 곱하고 편향을 더함
        # y = xW^T + b

        self.liner1 = nn.Linear(input_dim, 512)  # 8 -> 512
        self.liner2 = nn.Linear(512, 256)        # 512 -> 256
        self.liner3 = nn.Linear(256, 128)        # 256 -> 128
        self.liner4 = nn.Linear(128, 64)         # 128 -> 64
        self.liner5 = nn.Linear(64, 32)          # 64 -> 32
        self.liner6 = nn.Linear(32, output_dim)  # 32 -> 1

        # 활성화 함수 : 음수는 0, 양수는 그대로 반환
        # 신경망이 복잡한 비선형 관계를 학습하도록 도와줌
        self.relu = nn.ReLU()

        # 드롭아웃 : 훈련 중 일부 뉴런의 출력값을 무작위로 0으로 만듦
        # 과적합을 줄이기 위해 사용
        self.dropout = nn.Dropout(0.3)

        # 주의 : 현재 forward()에서 dropout을 호출하지 않으므로
        # 실제로 드롭아웃은 적용되지 않음

        print('=======================')


    # 순전파 함수
    # 입력 데이터가 어떤 레이어를 거쳐 출력될지 정의
    def forward(self, x):

        x = self.liner1(x)   # (32, 8) -> (32, 512)
        x = self.relu(x)     # 활성화 함수 적용

        x = self.liner2(x)   # (32, 512) -> (32, 256)
        x = self.liner3(x)   # (32, 256) -> (32, 128)
        x = self.relu(x)     # 활성화 함수 적용

        x = self.liner4(x)   # (32, 128) -> (32, 64)
        x = self.relu(x)     # 활성화 함수 적용

        x = self.liner5(x)   # (32, 64) -> (32, 32)
        x = self.liner6(x)   # (32, 32) -> (32, 1)

        # 최종 예측값 반환
        # 회귀 모델이므로 마지막에 별도의 활성화 함수 없이 출력
        return x


# 모델 인스턴스화
# 입력 특성 8개, 출력값 1개
# .to(DEVICE) : 모델의 파라미터를 CPU 또는 GPU로 이동

model = Model(8, 1).to(DEVICE)


########## 3. 컴파일 및 훈련 ##########

# criterion : 손실함수 (예측값과 실제값의 차이를 계산)
# 회귀 모델이므로 MSELoss 사용

# criterion = nn.BCELoss()  # 이진분류에서 사용하는 손실함수
criterion = nn.MSELoss()    # 평균제곱오차


# optimizer : 가중치와 편향을 갱신하는 역할
# model.parameters() : 모델이 학습해야 하는 가중치와 편향
# lr=0.01 : 학습률 (가중치를 얼마나 변경할지 결정하는 값)

optimizer = optim.SGD(model.parameters(), lr=0.01)


# 3-1. 훈련 함수 정의

# model     : 학습할 모델
# criterion : 손실함수
# optimizer : 가중치를 갱신하는 도구
# loader    : 배치 단위로 데이터를 제공하는 DataLoader

def train(model, criterion, optimizer, loader):

    # 모델을 훈련 모드로 변경
    # Dropout, BatchNorm 등이 훈련 방식으로 동작하도록 설정
    model.train()

    # 한 epoch 동안 발생한 배치별 loss를 누적할 변수
    total_loss = 0


    # loader에서 데이터를 32개씩 꺼내서 반복
    # 훈련 데이터 전체를 사용하므로 총 516번 반복

    for x_batch, y_batch in loader:

        # ① 기울기 초기화
        # PyTorch는 기울기를 누적하므로
        # 이전 배치에서 계산된 기울기를 초기화
        optimizer.zero_grad()


        # ② 순전파 (Forward Propagation)
        # model(x_batch)를 호출하면 forward()가 실행됨
        # 입력 데이터 32개의 주택 가격을 예측

        hypothesis = model(x_batch)


        # ③ 손실 계산
        # 예측값과 실제값의 차이를 MSELoss로 계산

        loss = criterion(hypothesis, y_batch)


        # ④ 역전파 (Backward Propagation)
        # 손실을 줄이기 위해 각 가중치에 대한 기울기를 계산
        # 아직 가중치 자체가 변경되는 것은 아님

        loss.backward()


        # ⑤ 가중치 갱신
        # backward()에서 구한 기울기를 이용해
        # 가중치와 편향을 실제로 변경

        optimizer.step()


        # ⑥ 손실 누적
        # loss.item() : 스칼라 텐서를 파이썬 숫자로 변환
        # 현재 배치의 loss를 total_loss에 더함

        total_loss += loss.item()


    # 전체 배치의 평균 손실 반환
    # len(loader) = 배치 개수 (516개)
    return total_loss / len(loader)


# 3-2. 모델 훈련 실행

epochs = 100  # 전체 훈련 데이터를 100번 학습

for epoch in range(1, epochs + 1):

    # train()을 한 번 호출하면 1 epoch 학습
    # train() 내부에서는 516개의 배치를 학습함

    loss = train(model, criterion, optimizer, train_loader)

    # 해당 epoch의 평균 손실 출력
    print('epoch:{}, loss:{}'.format(epoch, loss))


########## 4. 평가 및 예측 ##########

# 훈련이 끝난 모델의 성능을 테스트 데이터로 평가
# 평가에서는 가중치를 변경하지 않음

def evaluate(model, criterion, loader):

    # 모델을 평가 모드로 변경
    # Dropout 비활성화, BatchNorm 평가 방식으로 변경
    model.eval()

    # 배치별 손실을 누적할 변수
    total_loss = 0

    # 배치마다 나오는 예측값을 저장할 리스트
    y_predict = []

    # 배치마다 나오는 실제 정답을 저장할 리스트
    y_test2 = []


    # 평가에서는 역전파가 필요하지 않으므로
    # 기울기 계산을 위한 연산 기록을 하지 않음
    # 메모리 사용량을 줄이고 평가 효율을 높임

    with torch.no_grad():

        # 테스트 데이터를 32개씩 꺼냄
        # 테스트 데이터 4128개 / 32 = 129번 반복

        for x_batch, y_batch in loader:

            # 순전파 : 주택 가격 예측
            y_pred = model(x_batch)

            # 예측값과 실제값의 손실 계산
            loss2 = criterion(y_pred, y_batch)

            # 배치별 손실 누적
            total_loss += loss2.item()


            # 배치별 예측값을 리스트에 저장
            # 한 번 반복할 때마다 (32, 1) 텐서가 추가됨

            y_predict.append(y_pred)


            # 배치별 실제 정답을 리스트에 저장
            # 예측값과 실제값의 순서를 맞추기 위함

            y_test2.append(y_batch)


    # torch.cat() : 여러 텐서를 하나의 텐서로 합침
    # dim=0 : 행 방향으로 이어 붙임
    # (32, 1) 텐서 129개 -> (4128, 1)

    y_predict = torch.cat(y_predict, dim=0)
    y_test2 = torch.cat(y_test2, dim=0)


    # 반환값 3개
    # ① 테스트 데이터의 평균 손실
    # ② 전체 예측값
    # ③ 전체 실제 정답

    return total_loss / len(loader), y_predict, y_test2


# 4-1. 평가 함수 호출

# evaluate()에서 반환한 3개의 값을 각각의 변수에 저장

last_loss, y_predict, y_test2 = evaluate(
    model, criterion, test_loader
)

print('최종 loss :', last_loss)


# 첫 번째 테스트 데이터의 예측값과 실제값 확인

print(y_predict[0])  # 모델이 예측한 주택 가격
print(y_test2[0])    # 실제 주택 가격


# 4-2. PyTorch 텐서를 넘파이 배열로 변환

# detach() : 역전파 계산 그래프에서 텐서를 분리
# cpu()    : GPU에 있는 텐서를 CPU로 이동
# numpy()  : PyTorch 텐서를 넘파이 배열로 변환

# 회귀 모델은 연속적인 수치를 예측하므로 반올림하지 않음
# y_predict = np.round(y_predict.detach().cpu().numpy())

y_predict = y_predict.detach().cpu().numpy()
y_test = y_test2.detach().cpu().numpy()


# 4-3. R2 Score (결정계수)

# 실제값과 예측값을 비교하여 회귀 모델의 성능을 평가
# 1에 가까울수록 예측 성능이 좋음
# 0이면 실제값의 평균으로 예측하는 기준 모델과 같은 성능
# 음수이면 평균으로 예측하는 것보다 성능이 나쁨

R2 = r2_score(y_test, y_predict)

print('R2 :', R2)
