# ==========================================================
# 사전 학습 : 함수(Function)와 클래스(Class)
# ==========================================================

# [함수 Function]
# 특정 기능을 수행하는 코드를 하나로 묶어 놓은 것
# 필요한 데이터를 매개변수로 전달하여 기능을 실행
# 반복해서 사용할 수 있으므로 코드의 재사용성이 높아짐

# 예시:
# train_test_split(
#     x, y, train_size=0.9, shuffle=True,
#     random_state=1235, stratify=y,
# )

# [클래스 Class]
# 데이터(속성)와 기능(메서드)을 하나로 묶어서
# 객체를 생성할 수 있도록 만든 설계도

# 함수 : 특정 기능을 정의
# 클래스 : 데이터와 기능을 함께 관리하는 객체의 설계도

# 객체(Object) : 클래스를 통해 만들어진 실체
# 인스턴스(Instance) : 특정 클래스로부터 생성된 객체
# 메서드(Method) : 클래스에 정의된 함수
# 속성(Attribute) : 객체가 가지고 있는 데이터나 구성 요소


# ==========================================================
# 0. 라이브러리 불러오기
# ==========================================================

import numpy as np              # 배열 및 수치 연산
import torch                    # PyTorch 기본 라이브러리
import torch.nn as nn           # 신경망 계층 및 손실 함수
import torch.optim as optim     # 옵티마이저

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import random                   # Python 난수 생성 라이브러리


# ==========================================================
# 0-1. 랜덤 시드 고정 (Random Seed)
# ==========================================================

# 딥러닝에서는 무작위 연산이 여러 곳에서 발생함
#
# 1. 모델의 초기 가중치 설정
# 2. 데이터 셔플
# 3. Dropout
# 4. 무작위 데이터 추출
#
# 랜덤 시드를 고정하면 동일한 난수 생성 순서를
# 재현할 수 있어 실험 결과를 비교하기 쉬워짐

SEED = 33333

# Python 기본 random 라이브러리의 난수 고정
random.seed(SEED)

# NumPy의 기본 난수 생성기 고정
np.random.seed(SEED)

# PyTorch의 난수 시드 고정
# CPU 및 CUDA 장치의 난수 생성에 적용
torch.manual_seed(SEED)

# 현재 CUDA 장치의 난수 시드 고정
# torch.manual_seed()에서도 CUDA 시드를 설정하므로
# 현재 코드에서는 일부 역할이 중복됨
torch.cuda.manual_seed(SEED)

# 주의:
# 시드를 고정한다고 모든 GPU 연산의 결과가
# 반드시 동일해지는 것은 아님
# 하드웨어, 라이브러리 버전, 비결정적 연산 등의
# 영향을 받을 수 있음


# ==========================================================
# 0-2. GPU 사용 환경 설정
# ==========================================================

# CUDA 사용 가능 여부 확인
# 사용 가능 : True
# 사용 불가 : False
USE_CUDA = torch.cuda.is_available()

# GPU 사용 가능하면 cuda, 아니면 cpu 선택
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

# PyTorch 버전과 사용 장치 확인
print('torch', torch.__version__, '사용 device :',DEVICE )


# ==========================================================
# 1. 데이터
# ==========================================================

# Iris 붓꽃 데이터셋 불러오기
# 전체 데이터 : 150개
# 입력 특성 : 4개
# 분류 클래스 : 3개
datasets = load_iris()

# 입력 데이터 Feature
# 꽃받침 길이, 꽃받침 너비, 꽃잎 길이, 꽃잎 너비
# shape : (150, 4)
x = datasets.data

# 정답 데이터 Target
# 0 : Setosa
# 1 : Versicolor
# 2 : Virginica
# shape : (150,)
y = datasets.target


# ----------------------------------------------------------
# 1-1. 학습 및 테스트 데이터 분리
# ----------------------------------------------------------

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state= 1235,
    stratify=y,
)

# train_size=0.9 : 학습 데이터 90%
# shuffle=True : 데이터를 무작위로 섞음
# random_state=1235 : 데이터 분리 시 난수 고정
# stratify=y : 클래스별 데이터 비율 유지
#
# 위에서 설정한 SEED=33333과
# random_state=1235는 서로 독립적인 설정임
#
# 분리 후 shape
# x_train : (135, 4)
# x_test  : (15, 4)
# y_train : (135,)
# y_test  : (15,)


# ----------------------------------------------------------
# 1-2. Standard Scaling (표준화)
# ----------------------------------------------------------

# StandardScaler라는 클래스에서 scaler 객체 생성
#
# StandardScaler : 클래스
# scaler : 생성된 인스턴스를 참조하는 변수
#
# 클래스 내부의 fit_transform(), transform()이라는
# 메서드를 scaler 객체를 통해 사용할 수 있음

scaler = StandardScaler()

# 학습 데이터의 열별 평균과 표준편차 계산 후 표준화
#
# fit : 평균과 표준편차를 계산하고 객체에 저장
# transform : 저장된 평균과 표준편차로 데이터 변환
#
# 표준화 공식 : (x - 평균) / 표준편차

x_train = scaler.fit_transform(x_train)

# 테스트 데이터는 학습 데이터에서 구한 기준으로 변환
# scaler 객체가 학습 데이터의 평균과 표준편차를
# 속성으로 저장하고 있으므로 재사용할 수 있음

x_test = scaler.transform(x_test)

# y는 0, 1, 2라는 클래스 번호이므로
# 스케일링을 하지 않음


# ----------------------------------------------------------
# 1-3. NumPy 배열을 PyTorch Tensor로 변환
# ----------------------------------------------------------

# 입력 데이터는 실수형 float32 사용
# .to(DEVICE) : 연산 장치로 이동

# shape : (135, 4)
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)

# shape : (15, 4)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

# CrossEntropyLoss를 클래스 인덱스 방식으로 사용할 때
# 정답은 정수형 torch.long을 사용
#
# torch.long과 torch.int64는 동일한 자료형
# One-Hot Encoding 및 unsqueeze() 필요 없음

# shape : (135,)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)

# shape : (15,)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)


# ==========================================================
# 2. 모델 구성
# ==========================================================

# ----------------------------------------------------------
# 2-1. 기존 Sequential 방식
# ----------------------------------------------------------

# nn.Sequential()
# 여러 계층을 작성한 순서대로 실행하는 모델

# model = nn.Sequential(
#     nn.Linear(4, 64),
#     nn.ReLU(),
#     nn.Linear(64, 32),
#     nn.ReLU(),
#     nn.Linear(32, 32),
#     nn.ReLU(),
#     nn.Linear(32, 16),
#     nn.Linear(16, 3),
#
# ).to(DEVICE)


# ----------------------------------------------------------
# 2-2. Class 방식으로 모델 정의
# ----------------------------------------------------------

# class : 클래스를 정의하는 파이썬 키워드
# Model : 직접 정의한 클래스의 이름
# nn.Module : PyTorch 신경망의 기본 클래스
#
# class Model(nn.Module)
# nn.Module을 부모 클래스로 상속받아
# Model이라는 자식 클래스를 정의한다는 의미
#
# 상속을 통해 다음과 같은 기능을 사용할 수 있음
#
# model.parameters() : 모델 파라미터 가져오기
# model.train()      : 학습 모드 설정
# model.eval()       : 평가 모드 설정
# model.to(DEVICE)   : 연산 장치 이동
# model.state_dict() : 모델 파라미터 정보 가져오기
#
# nn에 있는 모든 기능을 상속받는 것이 아니라
# nn.Module이 제공하는 기능을 상속받는 것임

class Model(nn.Module):


    # ------------------------------------------------------
    # __init__() : 객체 초기화 메서드
    # ------------------------------------------------------

    # Model 클래스로 객체를 생성할 때 자동으로 실행됨
    #
    # self : 생성된 객체 자신을 가리키는 매개변수
    # input_dim : 입력 특성 개수
    # output_dim : 출력 특성 또는 클래스 개수
    #
    # Model(4, 3)을 실행하면
    # input_dim = 4
    # output_dim = 3
    # 으로 전달됨
    #
    # self는 객체가 자동으로 전달받으므로
    # Model()을 호출할 때 직접 입력하지 않음

    def __init__(self, input_dim, output_dim):


        # --------------------------------------------------
        # 부모 클래스 초기화
        # --------------------------------------------------

        # super() : 부모 클래스의 기능에 접근
        # super().__init__() : 부모 클래스의 초기화 실행
        #
        # 상속 자체는 class Model(nn.Module)에서 이루어짐
        # 여기서는 상속받은 nn.Module을 초기화하는 것임
        #
        # PyTorch가 모델의 계층과 파라미터를 관리할 수
        # 있도록 필요한 내부 구조를 초기화함
        #
        # 반드시 Linear 등의 계층을 등록하기 전에 실행

        super().__init__()

        # 아래와 같은 의미로 사용할 수 있음
        # super(Model, self).__init__()


        # --------------------------------------------------
        # 모델에 필요한 계층 정의 및 등록
        # --------------------------------------------------

        # self.변수명
        # 생성된 객체에 속성을 저장할 때 사용
        #
        # nn.Linear()는 Linear 클래스의 인스턴스를 생성
        # 생성한 Linear 객체를 self.liner1 속성에 저장
        #
        # nn.Module은 self에 할당된 하위 모듈을 등록하여
        # 내부 가중치와 편향을 관리함
        #
        # 이 단계에서는 계층을 생성하고 초기 가중치와
        # 편향을 준비하는 것이지 순전파를 하는 것은 아님

        # 입력 특성 4개 → 출력 특성 64개
        self.liner1 = nn.Linear(input_dim, 64)

        # 입력 특성 64개 → 출력 특성 32개
        self.liner2 = nn.Linear(64,32)

        # 입력 특성 32개 → 출력 특성 32개
        self.liner3 = nn.Linear(32,32)

        # 입력 특성 32개 → 출력 특성 16개
        self.liner4 = nn.Linear(32,16)

        # 입력 특성 16개 → 출력 클래스 3개
        self.liner5 = nn.Linear(16, output_dim)


        # --------------------------------------------------
        # 활성화 함수 정의
        # --------------------------------------------------

        # ReLU(Rectified Linear Unit)
        # 음수는 0, 양수는 그대로 반환
        #
        # f(x) = max(0, x)
        #
        # 신경망에 비선형성을 부여
        # 동일한 ReLU 객체를 forward()에서 재사용할 수 있음
        # ReLU 자체에는 학습할 가중치가 없음

        self.relu = nn.ReLU()


        # --------------------------------------------------
        # Dropout 계층 정의
        # --------------------------------------------------

        # Dropout : 과적합 방지를 위한 정규화 기법
        #
        # 학습할 때 활성화값을 일정 확률로 0으로 설정하여
        # 특정 특징에 지나치게 의존하지 않도록 함
        #
        # Dropout은 가중치 자체를 삭제하는 것이 아님
        # 학습 과정에서 일부 활성화값을 일시적으로 0으로 만듦
        #
        # 학습 모드에서만 적용
        # 평가 모드에서는 적용하지 않음

        # p=0.2
        # 각 활성화값을 20% 확률로 0으로 설정
        # 80% 확률로 유지
        self.dropout1 = nn.Dropout(0.2)

        # p=0.5
        # 각 활성화값을 50% 확률로 0으로 설정
        # 50% 확률로 유지
        self.dropout2 = nn.Dropout(0.5)

        # PyTorch와 TensorFlow Keras 모두
        # Dropout(0.2)는 20%를 제거하는 의미임

        # 객체를 생성할 때 __init__()이 실행되었는지 확인
        print('==============')

        # 여기까지는 모델에 필요한 계층을 생성하고 등록함
        # 아직 입력 데이터 x에 대한 순전파는 하지 않았음


    # ------------------------------------------------------
    # forward() : 순전파 방법 정의
    # ------------------------------------------------------

    # forward는 nn.Module에서 제공하는 규칙에 따라
    # 사용자가 직접 구현하는 메서드
    #
    # model(x)를 실행하면 nn.Module의 호출 기능을 통해
    # 내부적으로 forward(x)가 실행됨
    #
    # __init__() : 어떤 계층을 사용할 것인가?
    # forward()  : 그 계층들을 어떤 순서로 실행할 것인가?
    #
    # forward()는 model(x)가 호출될 때마다 실행됨
    # 학습, 평가, 예측 모두 forward()를 사용함

    def forward(self, x):

        # 입력 x : (135, 4) - 학습 기준

        # 첫 번째 Linear 계층 실행
        # (135, 4) → (135, 64)
        x = self.liner1(x)

        # ReLU 활성화 함수 적용
        # (135, 64) → (135, 64)
        x = self.relu(x)

        # 두 번째 Linear 계층 실행
        # (135, 64) → (135, 32)
        x = self.liner2(x)

        # ReLU 적용
        # Shape 유지
        x = self.relu(x)

        # Dropout1 적용
        # 학습 모드에서 각 활성화값을 20% 확률로 제거
        # (135, 32) Shape 유지
        x = self.dropout1(x)

        # 세 번째 Linear 계층 실행
        # (135, 32) → (135, 32)
        x = self.liner3(x)

        # ReLU 적용
        x = self.relu(x)

        # 네 번째 Linear 계층 실행
        # (135, 32) → (135, 16)
        x = self.liner4(x)

        # Dropout2 적용
        # 학습 모드에서 각 활성화값을 50% 확률로 제거
        # (135, 16) Shape 유지
        x = self.dropout2(x)

        # 다섯 번째 Linear 계층 실행
        # (135, 16) → (135, 3)
        #
        # 클래스별 Logits 3개 출력
        # CrossEntropyLoss를 사용하기 때문에
        # Softmax는 별도로 적용하지 않음
        x = self.liner5(x)

        # 최종 순전파 결과 반환
        # 반환값 shape : (135, 3)
        return(x)

        # forward()는 실제 순전파의 연산 순서를 정의한 것
        # model(x)를 호출해야 이 코드가 실행됨


# ----------------------------------------------------------
# 2-3. 모델 객체 생성 (인스턴스 생성)
# ----------------------------------------------------------

# 위에서 정의한 Model 클래스를 이용해 실제 객체 생성
#
# Model : 클래스(설계도)
# model : 생성된 인스턴스를 참조하는 변수
#
# Model(4, 3)을 실행하는 순간 __init__() 자동 호출
#
# input_dim = 4
# output_dim = 3
#
# 각 Linear 계층의 가중치와 편향이 초기화됨
#
# .to(DEVICE)
# 모델에 등록된 파라미터와 버퍼를 GPU 또는 CPU로 이동

model = Model(4, 3).to(DEVICE)


# ==========================================================
# 3. 컴파일, 훈련
# ==========================================================

# ----------------------------------------------------------
# 3-1. 손실 함수 정의
# ----------------------------------------------------------

# CrossEntropyLoss : 다중 분류 손실 함수
#
# nn.CrossEntropyLoss : 클래스
# criterion : 생성된 손실 함수 객체
#
# 내부적으로 LogSoftmax + NLLLoss 계산
#
# 모델 출력 : 클래스별 Logits, shape (135, 3)
# 실제 정답 : 클래스 번호, shape (135,)
#
# 클래스 번호를 정답으로 전달하면
# One-Hot Encoding 및 Softmax 별도 적용 불필요

criterion = nn.CrossEntropyLoss()


# ----------------------------------------------------------
# 3-2. 옵티마이저 정의
# ----------------------------------------------------------

# Adam : Adaptive Moment Estimation
#
# optim.Adam : 클래스
# optimizer : 생성된 Adam 객체
#
# model.parameters()
# 모델에 등록된 학습 가능한 파라미터 가져오기
#
# lr=0.01 : 학습률
#
# optimizer 객체는 가중치 갱신 기능뿐 아니라
# 학습률, 기울기의 이동평균 등 학습 상태도 관리함

optimizer = optim.Adam(model.parameters(), lr=0.01) #


# ----------------------------------------------------------
# 3-3. 학습 함수 정의
# ----------------------------------------------------------

# def : 함수를 정의하는 파이썬 키워드
# train : 함수 이름
#
# 매개변수(Parameter)
# model     : 학습할 모델 객체
# criterion : 손실 함수 객체
# optimizer : 옵티마이저 객체
# x         : 입력 데이터
# y         : 실제 정답
#
# 필요한 객체와 데이터를 전달받아 학습 기능 수행
# 다른 모델이나 데이터에도 재사용할 수 있음

def train(model, criterion, optimizer, x, y):

    # 모델을 학습 모드로 설정하는 메서드
    #
    # Dropout 활성화
    # BatchNorm 사용 시 학습 방식으로 동작
    #
    # 모델 생성 직후에는 기본적으로 학습 모드이므로
    # 현재 코드의 첫 학습에서는 Dropout이 정상 동작함
    #
    # 단, 평가 후 다시 학습할 경우에는
    # 반드시 model.train()으로 학습 모드로 되돌려야 함
    #
    # 현재는 기존 코드 유지 목적으로 주석 상태 유지

    # model.train()

    # 이전 반복에서 계산된 기울기 초기화
    #
    # PyTorch는 backward() 실행 시 기울기를 누적하므로
    # 새로운 학습 전에 기존 기울기 초기화 필요

    optimizer.zero_grad()


    # ------------------------------------------------------
    # 순전파 (Forward Propagation)
    # ------------------------------------------------------

    # model(x)를 호출하면
    # Model 클래스의 forward(self, x)가 내부적으로 실행됨
    #
    # 학습 모드이므로 Dropout1, Dropout2 적용
    #
    # 입력 shape : (135, 4)
    # 출력 shape : (135, 3)
    #
    # 이 과정에서 역전파에 필요한 계산 그래프가 생성됨

    hypothesis = model(x)

    # 모델의 Logits와 실제 정답을 비교하여 Loss 계산
    loss = criterion(hypothesis, y)


    # ------------------------------------------------------
    # 역전파 (Backward Propagation)
    # ------------------------------------------------------

    # 연쇄법칙(Chain Rule)을 이용하여
    # 각 파라미터에 대한 Loss의 기울기 계산
    #
    # 계산된 기울기는 파라미터의 .grad에 저장됨
    # 아직 가중치가 갱신된 것은 아님

    loss.backward()

    # Adam 알고리즘으로 가중치와 편향 갱신
    # backward()에서 계산된 기울기를 사용

    optimizer.step()

    # 스칼라 Tensor인 Loss를 Python 숫자로 변환하여 반환
    return loss.item()


# ----------------------------------------------------------
# 3-4. 반복 학습
# ----------------------------------------------------------

# 전체 학습 데이터 135개를 200번 반복 학습
# 현재는 전체 데이터를 한 번에 학습하는 Full Batch 방식

epochs = 200

for epoch in range(1, epochs+1):

    # train() 함수 호출
    #
    # model, criterion, optimizer 객체와
    # x_train, y_train 데이터를 함수에 전달
    #
    # 1회 호출마다 다음 과정 수행
    # 기울기 초기화 → 순전파 → Loss 계산
    # → 역전파 → 가중치 갱신

    loss = train(model, criterion, optimizer, x_train, y_train)

    # 현재 Epoch 및 Loss 출력
    print('epochs:{}, loss: {}'.format(epoch, loss))


# ==========================================================
# 4. 평가 및 예측
# ==========================================================

# ----------------------------------------------------------
# 4-1. 평가 함수 정의
# ----------------------------------------------------------

# evaluate() : 사용자 정의 함수
#
# model     : 학습 완료된 모델 객체
# criterion : 손실 함수 객체
# x         : 평가용 입력 데이터
# y         : 평가용 실제 정답

def evaluate(model, criterion, x, y):

    # 모델을 평가 모드로 변경
    #
    # nn.Module로부터 상속받은 메서드
    #
    # Dropout1, Dropout2를 비활성화
    # Dropout 계층이 삭제되는 것이 아니라
    # 입력값을 그대로 통과시키도록 동작이 변경됨
    #
    # model.eval()은 기울기 추적 중단 기능과는 다름

    model.eval()

    # 역전파에 필요한 기울기 추적을 비활성화
    # 평가 시 불필요한 계산 그래프 생성 방지

    with torch.no_grad():

        # 학습된 모델로 테스트 데이터 순전파
        #
        # Model 클래스의 forward()가 내부적으로 실행됨
        # 평가 모드이므로 Dropout은 입력을 그대로 반환
        #
        # 입력 : (15, 4)
        # 출력 : (15, 3)

        y_pred = model(x)

        # 예측 Logits와 실제 정답을 비교하여 Loss 계산
        #
        # y_pred : (15, 3)
        # y      : (15,)
        #
        # CrossEntropyLoss 내부에서 LogSoftmax 계산

        loss2 = criterion(y_pred, y)

    # 평가 Loss를 Python 숫자로 변환하여 반환
    #
    # 전체 실행 순서상 201번째 순전파
    # 역전파 및 가중치 갱신은 없음

    return loss2.item()


# 평가 함수 호출
# 테스트 데이터 15개를 이용하여 최종 Loss 계산
last_loss = evaluate(model, criterion, x_test, y_test)

print('최종 loss :', last_loss)


# ----------------------------------------------------------
# 4-2. 모델 예측
# ----------------------------------------------------------

# 평가 함수는 Loss만 반환했으므로
# 예측 클래스 번호를 얻기 위해 모델을 다시 호출
#
# 전체 실행 순서상 202번째 순전파
#
# model.eval() 상태가 계속 유지되므로
# Dropout은 비활성화된 상태로 실행됨
#
# 단, torch.no_grad() 블록 밖이므로
# 이 순전파에서는 기울기 추적이 활성화됨
#
# 입력 shape : (15, 4)
# 출력 shape : (15, 3)

y_predict = model(x_test)

# 첫 번째 데이터의 클래스별 Logits 확인
# print(y_predict[0])


# ----------------------------------------------------------
# 4-3. 예측 클래스 번호 추출
# ----------------------------------------------------------

# torch.argmax()
# 가장 큰 값이 위치한 인덱스를 반환
#
# dim=1 : 각 데이터의 클래스 방향으로 비교
#
# 예시:
# [79.0798, 38.7727, -80.1424]
# 가장 큰 값의 인덱스 : 0
#
# Softmax를 적용해도 값의 크기 순서는 동일하므로
# 클래스 번호만 구할 때는 Softmax가 필요 없음
#
# shape : (15, 3) → (15,)
# dtype : float32 → int64
#
# GPU Tensor 상태에서 argmax 연산 수행

y_predict = torch.argmax(y_predict, dim=1)

# 첫 번째 데이터의 예측 클래스 번호 확인
print(y_predict[0]) #tensor(0, device='cuda:0')


# ----------------------------------------------------------
# 4-4. Tensor를 NumPy 배열로 변환
# ----------------------------------------------------------

# detach() : 계산 그래프에서 Tensor 분리
# cpu()    : GPU 데이터를 CPU로 이동
# numpy()  : CPU Tensor를 NumPy 배열로 변환
#
# argmax 결과는 이미 기울기 추적을 하지 않는
# 정수형 Tensor이므로 detach()는 필수가 아님
#
# 기존 코드 유지 목적으로 그대로 작성
#
# shape : (15,) 유지

y_predict = y_predict.detach().cpu().numpy()

# NumPy 배열의 첫 번째 값 출력
print(y_predict[0]) #0


# ----------------------------------------------------------
# 4-5. 실제 정답 변환 및 정확도 계산
# ----------------------------------------------------------

# 실제 정답도 NumPy 배열로 변환
#
# y_test는 처음부터 클래스 번호로 되어 있으므로
# argmax를 적용하지 않음
#
# shape : (15,) 유지

y_test = y_test.detach().cpu().numpy()

# 실제 정답과 예측값을 같은 위치끼리 비교
# 맞힌 데이터 개수 / 전체 데이터 개수

acc_score = accuracy_score(y_test, y_predict)

print("acc_score:", acc_score)

# acc_score: 1.0
# 테스트 데이터 15개 중 15개를 정확하게 분류함


# ==========================================================
# 5. 기존 학습 결과 기록
# ==========================================================

# [실험 결과 1]
# epochs:200, loss: 0.05601225420832634
# 최종 loss : 0.0017860811203718185
# tensor(0, device='cuda:0')
# 0
# acc_score: 1.0

# [실험 결과 2]
# epochs:200, loss: 0.00808294303715229
# 최종 loss : 0.011726142838597298
# tensor(0, device='cuda:0')
# 0
# acc_score: 1.0

# 두 실험 모두 정확도는 100%이지만
# 실제 정답 클래스에 대한 모델의 예측 확률이 다르면
# CrossEntropyLoss도 서로 다르게 나올 수 있음
#
# 정확도가 같다고 Loss까지 동일한 것은 아님