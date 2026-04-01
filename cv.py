import pandas as pd
import torch
from torch import nn
import time
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
df = pd.read_csv("data/SMSSpamCollection", sep="\t", header=None, names=["type", "message"])
df['spam'] = df['type'] == 'spam'
df.drop('type',axis=1,inplace=True)
df_train = df.sample(frac=0.8, random_state=42)
#print(df_train)
df_val = df.drop(index=df_train.index)
#print(df_train)


cv = CountVectorizer(max_features=5000)
messages_train = cv.fit_transform(df_train['message'])
messages_val = cv.transform(df_val['message'])
#print(messages[0,:])
#print(cv.get_feature_names_out()[928])

x_train = torch.tensor(messages_train.todense(),dtype=torch.float32)
y_train = torch.tensor(df_train['spam'].values,dtype=torch.float32).reshape((-1,1))
x_val = torch.tensor(messages_val.todense(),dtype=torch.float32)
y_val = torch.tensor(df_val['spam'].values,dtype=torch.float32).reshape((-1,1))


model = nn.Linear(5000,1)
loos_fn = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(),lr=0.02)
losses = []
start_time = time.time()
for i in range(0,10000):
    optimizer.zero_grad()
    outputs = model(x_train)
    loss = loos_fn(outputs,y_train)
    loss.backward()
    optimizer.step()

    if i%1000==0:
        print(loss)
        losses.append(loss)
    
end_time = time.time()
print(f"Training took {end_time-start_time} seconds")
def evavulate_model(X,y):
    model.eval()
    with torch.no_grad():
        pred =nn.functional.sigmoid(model(x_train))>0.25
        print(pred)
        print("accuracy", (pred==y_train).type(torch.float32).mean())
        
        print("sensitivity", (pred[y_train==1]==y_train[y_train==1]).type(torch.float32).mean())
        print("specificity", (pred[y_train==0]==y_train[y_train==0]).type(torch.float32).mean())
        print("precision", (pred[pred==1]==y_train[pred==1]).type(torch.float32).mean())


#evavulate_model(x_train, y_train)
evavulate_model(x_val, y_val)

custom_messages = cv.transform([
    "We have release a new product, do you want to buy it?", 
    "Winner! Great deal, call us to get this product for free",
    "Tomorrow is my birthday, do you come to the party?"
])
X_custom = torch.tensor(custom_messages .todense(), dtype=torch.float32)
model.eval()
with torch.no_grad():
    y_custom = nn.functional.sigmoid(model(X_custom)) > 0.25
    print(y_custom)
