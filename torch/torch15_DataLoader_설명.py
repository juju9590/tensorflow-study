# torch14_00 copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

# import warnings
# warnings.filterwarnings("ignore")  #경고메시지 무시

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
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state= 1235,
    stratify=y,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 넘파이를 토치텐서로 변환
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)
# 이진분류는 0~1사이 값으로 float32로 하고, .unsqueeze(1)로 텐서로 만들어준다

######## torch 데이터셋 만들기 (대표형식) ########
from torch.utils.data import TensorDataset # x, y 합치기
from torch.utils.data import DataLoader    #batch 정의 => 데이터 셋에서 한다 (텐서플로우와 다른점)

####### 1. x, y 합치기 (TensorDataset)
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)
# print(train_set) # <torch.utils.data.dataset.TensorDataset object at 0x7d0b840fab90> 
# print(type(train_set)) #<class 'torch.utils.data.dataset.TensorDataset'>
print(len(train_set)) #512
print(train_set[0]) # x, y는 튜플
# (tensor([ 2.2825,  0.5932,  2.3165,  2.4089,  0.7067,  1.7358,  1.9321,  2.6166,
#          0.0267, -0.1927,  2.2057, -0.9431,  2.3535,  1.9956, -1.0213,  0.1727,
#          0.1230,  0.4708, -0.6537,  0.0142,  2.4265,  0.0165,  2.6874,  2.4618,
#         -0.1288,  0.8652,  0.9595,  1.9665, -0.2605,  0.1138], device='cuda:0'), tensor([0.], device='cuda:0'))

# print(train_set[0][0]) # 첫번째 데이터의 X
# print(train_set[0][1]) # 첫번째 데이터의 y, tensor([0.], device='cuda:0')

####### 2. batch를 정의한다 (DataLoader)
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)
# print(train_loader) #<torch.utils.data.dataloader.DataLoader object at 0x7282d3470890>
# print(len(train_loader)) #6
# print(train_loader[0]) #에러
# print(train_loader[0][0]) #에러 / 이터레이블 = 이터레이터 아님

# print(list(train_set[0]))

'''
print("=========== 이터레이터블 (이터레이터가 아님) 2가지 방법 ===================")
######## 이터레이터블 데이터 확인하기
for aaa in train_loader:
    print(aaa)
    break


#2. next()사용
bbb = iter(train_loader)
# aaa = bbb.next() # 파이썬 버전업 후 .next()는 없어져서 안 씀
# #AttributeError: '_SingleProcessDataLoaderIter' object has no attribute 'next'
aaa = next(bbb)
'''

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
        self.sigmoid = nn.Sigmoid()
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
        x = self.sigmoid(x)
        return(x)

# 인스턴스화 (init에 정의된 내용을 실행함수를 통해 인스턴스화 한다. )
model = Model(30, 1).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.BCELoss() 
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    # model.train()
    total_loss =0

    for x_batch, y_batch in loader:

        optimizer.zero_grad() # 초기화 (파이토치는 가중치가 누적되는 설계라 초기화 필요)

        # 순전파
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        # 역전파
        loss.backward() # 기울기 갱신
        optimizer.step() # 웨이트 갱신
        total_loss += loss.item()


    return total_loss/len(loader) #loss는 상대평가로 나누지 않아도 상관없다

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, train_loader)
    print('epochs:{}, loss: {}'.format(epoch, loss)) # =verbose




#4. 평가, 예측
def evaluate(model, criterion, loader): #평가에서는 기울기, 가중치 갱신이 필요없기 때문에 optimizer 빠짐
    model.eval() # Dropout, 배치노말라제이션 제외
    total_loss = 0

    y_predict = []
    y_test2 = []

    with torch.no_grad(): #기울기 갱신하지마라고 쓰는거임 (안전빵)
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred) # 예측값
            y_test2.append(y_batch) # 원값

    y_predict = torch.cat(y_predict, dim=0)
    y_test2 = torch.cat(y_test2, dim=0)

    return total_loss/len(loader), y_predict, y_test2

last_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)
print('최종 loss :', last_loss)

print(y_predict[0])
print(y_test2[0])

y_predict = np.round(y_predict.detach().cpu().numpy())
y_test = y_test2.detach().cpu().numpy()

acc_score = accuracy_score(y_test, y_predict)
print('acc :', acc_score)

# 최종 loss : 0.3894554674625397
# tensor([1.], device='cuda:0')
# tensor([1.], device='cuda:0')
# acc : 0.9649122807017544


