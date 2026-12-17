# 28-8 카피

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random
import time

## acc = 0.95 이상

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
datasets = load_wine()
x = datasets['data']
y = datasets['target']
print(x.shape, y.shape) #(178, 13) (178,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=999, shuffle=True, 
    stratify=y,
                )
print(x_train.shape, x_test.shape) # (124, 13) (54, 13)
print(y_train.shape, y_test.shape) # (124, 3) (54, 3)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 파이토치로 바꾸기 (넘파이를 토치텐서로 바꾸기)
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE) # 다중분류에서는 long = int64 로 잡아야 한다. 0,1,2 ....10 등으로 
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)


# 2. 모델구성
class Model(nn.Module): 
    def __init__(self, input_dim, output_dim): 
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 30) 
        self.linear2 = nn.Linear(30,120)
        self.linear3 = nn.Linear(120,260)
        self.linear4 = nn.Linear(260,80)
        self.linear5 = nn.Linear(80,40)
        self.linear6 = nn.Linear(40, output_dim)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax()        
    
    def forward(self, x): 
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        x = self.relu(x)        
        x = self.linear4(x)
        x = self.relu(x)        
        x = self.linear5(x)
        x = self.linear6(x)
        # x = self.softmax(x)
        return(x)

model = Model(13, 3).to(DEVICE)

# 3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()

    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 200
for epoch in range (1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epochs:{}, loss:{}'.format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
    return loss2.item()

# 클래스는 인스턴스화(Instantiation), 함수는 함수 호출(Function Call)
last_loss = evaluate(model, criterion, x_test, y_test)
print('최종 loss :', last_loss)

y_predict = model(x_test)

y_predict = torch.argmax(y_predict, dim=1)
print(y_predict[0]) #tensor(0, device='cuda:0')

y_predict = y_predict.detach().cpu().numpy()
print(y_predict[0]) #0

y_test = y_test.detach().cpu().numpy()
acc_score = accuracy_score(y_test, y_predict)
print("acc_score:", acc_score)

# 최종 loss : 0.9403336644172668
# tensor(0, device='cuda:0')
# 0
# acc_score: 0.6111111111111112