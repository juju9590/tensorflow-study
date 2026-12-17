
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

from torchvision.datasets import MNIST

# import warnings
# warnings.filterwarnings("ignore")  #경고메시지 무시

####### 랜덤 고정 #######
SEED = 33333
random.seed(SEED) #python 고정
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

####### GPU 환경설정 #######
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :',DEVICE )

#1. 데이터
path = './_data/torch/' #데이터 다운 받을 폴더 
train_datasets = MNIST(path, train=True, download=True)
test_datasets = MNIST(path, train=False, download=True)

####### 스케일링
x_train, y_train = train_datasets.data/255., train_datasets.targets
x_test, y_test = test_datasets.data/255., test_datasets.targets
print(x_train.shape, y_train.shape)
print(np.min(x_train.numpy()), np.max(x_train.numpy()))
# torch.Size([60000, 28, 28]) torch.Size([60000])
# 0.0 1.0

print(x_test.shape, y_test.shape)
print(np.min(x_test.numpy()), np.max(x_test.numpy()))
# torch.Size([10000, 28, 28]) torch.Size([10000])
# 0.0 1.0

##### reshape ( 28, 28) -> (784,)
x_train = x_train.reshape(-1,784)
print(x_train.shape) #torch.Size([60000, 784])

x_test = x_test.view(-1,784) #reshape와 거진 같다
print(x_test.shape) #torch.Size([10000, 784])

from torch.utils.data import TensorDataset, DataLoader
##### 00001. x, y합치기
train_dataset = TensorDataset(x_train, y_train)
test_dataset = TensorDataset(x_test, y_test)

##### 0002. 배치적용하기
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

##### 2. 모델 구성
class DNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(DNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features,128),
            nn.ReLU(),
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU(),
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Linear(128,64),
            nn.ReLU()
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(64,64),
            nn.ReLU(),
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(64,32),
            nn.ReLU(),
        )
        self.output_layer = nn.Linear(32,10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)

        return x

model = DNN(784).to(DEVICE)

#3. 컴파일, 훈련
criterion =nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4) #0.0001

def train(model, criterion, optimizer, loader):
    model.train()
    epoch_loss = 0
    epoch_acc = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()

        y_predict = torch.argmax(hypothesis, axis=1)
        acc = (y_predict == y_batch).float().mean() #배치에 대한 acc 
        #예시 :y_predict == y_batch ==>tensor([True, True, False, True, True])

        epoch_loss += loss.item()
        epoch_acc += acc

    return epoch_loss/len(loader), epoch_acc/len(loader)


def evaluate(model, criterion, loader):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        
                hypethesis = model(x_batch)
                loss = criterion(hypethesis, y_batch)
        
                y_predict = torch.argmax(hypethesis, axis=1)
                acc = (y_predict == y_batch).float().mean() 
        
                epoch_loss += loss.item()
                epoch_acc += acc
        
        return epoch_loss/len(loader), epoch_acc/len(loader)


EPOCH = 10
for epoch in range(1, EPOCH+1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch: {epoch}, loss : {loss:.4f}, acc : {acc:.3f},\
          val_loss:{val_loss:.4f}, val_acc : {val_acc:.3f}')


#4. 평가, 예측
loss, acc = evaluate(model, criterion, test_loader)
print('최종 Loss :', loss)
print('최종 acc :', acc)

# 2번씩 손으로 써보기