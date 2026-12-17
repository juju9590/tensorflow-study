# 함수 = 기능을 모아놓은것 > 사용법 : 재사용
# 예시 : 
# train_test_split(
#     x, y, train_size=0.9, shuffle=True, random_state= 1235,
#     stratify=y,
# )

# 클래스 = 함수와 비슷하지만, 기능 뿐 아니라 데이터도 넣을 수 있다.

# torch13_랜덤고정  copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

####### 랜덤 고정 #######
SEED = 33333
random.seed(SEED) #python 고정
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
########################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :',DEVICE )

#1. 데이터
datasets = load_iris()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state= 1235,
    stratify=y,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 파이토치로 바꾸기
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)

#2. 모델구성
class Model(nn.Module): # 클래스에서의 괄호안을 상속 받는다, torch의 nn에 있는 모듈을 다 가져다 쓴다.
    def __init__(self, input_dim, output_dim): 
        #__init__ = 초기화, self = 클래스 자신, init 담에 self 온다
        # def model(input_dim, output_dim) 과 동일, 모델은 input_dim, output_dim 을 매개변수로 한다
        super().__init__() #nn.Module을 상속받다
        # super(Model, self).__init__() : nn.Module을 상속받다
        self.linear1 = nn.Linear(input_dim, 64) #클래스 안에서 만든 변수(=인스턴스) 는 self를 붙여준다
        self.linear2 = nn.Linear(64,32)
        self.linear3 = nn.Linear(32,32)
        self.linear4 = nn.Linear(32,16)
        self.linear5 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2) # 0.2를 드랍아웃 하고 0.8을 남긴다 (텐서플로우랑 반대)
        self.dropout2 = nn.Dropout(0.5) # 0.2를 드랍아웃 하고 0.8을 남긴다 (텐서플로우랑 반대)
        
        print('==============')
        # ㄴ 요기까지는 모델 구성 정의만 함
    
    def forward(self, x): #nn.Module 에서 forward 함수 가져옴
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout1(x)
        x = self.linear3(x)
        x = self.relu(x)        
        x = self.linear4(x)
        x = self.dropout2(x)
        x = self.linear5(x)
        return(x)
        # ㄴ 요기가 실제 실행할 모델 구성

# 인스턴스화 (init에 정의된 내용을 실행함수를 통해 인스턴스화 한다. )
model = Model(4, 3).to(DEVICE)


#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss() 
optimizer = optim.Adam(model.parameters(), lr=0.01) #

def train(model, criterion, optimizer, x, y):
    # model.train()
    optimizer.zero_grad() # 초기화 (파이토치는 가중치가 누적되는 설계라 초기화 필요)

    # 순전파
    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    # 역전파
    loss.backward() # 기울기 갱신
    optimizer.step() # 웨이트 갱신

    return loss.item()

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epochs:{}, loss: {}'.format(epoch, loss)) # =verbose

#4. 평가, 예측
def evaluate(model, criterion, x, y): #평가에서는 기울기, 가중치 갱신이 필요없기 때문에 optimizer 빠짐
    model.eval() # Dropout, 배치노말라제이션 제외

    with torch.no_grad(): #기울기 갱신하지마라고 쓰는거임 (안전빵)
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
    return loss2.item() 

last_loss = evaluate(model, criterion, x_test, y_test)
print('최종 loss :', last_loss)

y_predict = model(x_test)
# print(y_predict[0])


y_predict = torch.argmax(y_predict, dim=1) #다중분류라 argmax
print(y_predict[0]) #tensor(0, device='cuda:0')

y_predict = y_predict.detach().cpu().numpy() #그라디언트 없다면.cpu().numpy()만, 그라디언트 있다면  .detach().cpu().numpy() 다 쓰기 (전체 다 써도 무방)
print(y_predict[0]) #0

y_test = y_test.detach().cpu().numpy()
acc_score = accuracy_score(y_test, y_predict)
print("acc_score:", acc_score)
# acc_score: 1.0



# epochs:200, loss: 0.05601225420832634
# 최종 loss : 0.0017860811203718185
# tensor(0, device='cuda:0')
# 0
# acc_score: 1.0

# epochs:200, loss: 0.00808294303715229
# 최종 loss : 0.011726142838597298
# tensor(0, device='cuda:0')
# 0
# acc_score: 1.0








