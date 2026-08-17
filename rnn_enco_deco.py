import itertools
import re
from nltk.corpus import brown
import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import random
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix, recall_score, precision_score, f1_score

data = brown.tagged_sents(tagset='universal')

def clean_and_split(word, tag):
    if tag in [".",",","?","!"]:
        return [(word, ".")]

    # Lowercase everything
    word = word.lower()

    # If it's a number (digits + , or .), remove separators
    if re.fullmatch(r"[0-9.,]+", word):
        cleaned_num = re.sub(r"[.,]", "", word)
        return [(cleaned_num, tag)]

    # Special case: apostrophes (remove them but keep letters together)
    if "'" in word:
        cleaned = word.replace("'", "")
        return [(cleaned, tag)]

    # Otherwise, split by punctuation into multiple tokens
    parts = re.split(r"[^\w]+", word)  # split on non-alphanumeric
    parts = [p for p in parts if p]

    return [(p, tag) for p in parts]

cleaned_data = [
    list(itertools.chain.from_iterable(clean_and_split(word, tag) for (word, tag) in sent)) for sent in data
]
words = set(w.lower() for sent in cleaned_data for (w,_) in sent)
tags = sorted(set(t for sent in cleaned_data for (_,t) in sent))
tagtoind = {t:i for i,t in enumerate(tags)}
indtotag = {i:t for i,t in enumerate(tags)}
pad = '<pad>'
wordtoind ={pad:0}
for i, w in enumerate(words, start=1):
    wordtoind[w] = i

indtoword = {i:w for w,i in enumerate(wordtoind.items())}

path="/Applications/glove.6B/glove.6B.200d.txt"
my_emb_dict={}
with open(path, 'r', encoding='utf-8') as f:
    for line in f:
        vals = line.strip().split()
        word = vals[0]
        embs = np.asarray(vals[1:], dtype='float32')
        my_emb_dict[word] = embs

embedding_matrix = np.zeros((len(wordtoind), 200), dtype='float32')
for word, i in wordtoind.items():
    if word in my_emb_dict:
        embedding_matrix[i] = my_emb_dict[word]
    else:
        embedding_matrix[i] = np.random.normal(scale=0.6, size=(200,))

embedding_matrix=torch.tensor(embedding_matrix)

def encode_sent(sent, length=30):
    words , tags = zip(*sent)
    w_index = [wordtoind[w.lower()] for w in words]
    t_index =[tagtoind[t] for t in tags]
    w_index = w_index[:length]
    t_index = t_index[:length]
    if len(w_index)<length:
        w_index+=[wordtoind[pad]]*(length-len(w_index))
        t_index+=[-1]*(length-len(t_index))
    return torch.tensor(w_index, dtype=torch.long), torch.tensor(t_index, dtype=torch.long)

dataset = [encode_sent(s) for s in cleaned_data]
#random.shuffle(dataset)
train_data = dataset[:int(0.9*len(dataset))]
test_data = dataset[int(0.9*len(dataset)):]

class mydataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]

train_loader = DataLoader(mydataset(train_data), batch_size=64, shuffle=True)
test_loader = DataLoader(mydataset(test_data), batch_size=64)

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.w_f = nn.Linear(input_size, hidden_size)
        self.u_f = nn.Linear(hidden_size, hidden_size, bias=True)
        self.w_g = nn.Linear(input_size, hidden_size)
        self.u_g = nn.Linear(hidden_size, hidden_size, bias=True)
        self.w_i = nn.Linear(input_size, hidden_size)
        self.u_i = nn.Linear(hidden_size, hidden_size, bias=True)
        self.w_o = nn.Linear(input_size, hidden_size)
        self.u_o = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x_t, c_tp, h_tp):
        f_t = torch.sigmoid(self.w_f(x_t) + self.u_f(h_tp))
        g_t = torch.tanh(self.w_g(x_t) + self.u_g(h_tp))
        i_t = torch.sigmoid(self.w_i(x_t) + self.u_i(h_tp))
        o_t = torch.sigmoid(self.w_o(x_t) + self.u_o(h_tp))
        k_t = c_tp * f_t
        j_t = g_t * i_t
        c_t = j_t + k_t
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t
class Encoder(nn.Module):
    def __init__(self, embedding_matrix, hidden_size):
        super().__init__()
        words, em_dim = embedding_matrix.shape
        self.embedd = nn.Embedding.from_pretrained(embedding_matrix, padding_idx=0) #when it will encounter o it will use pad embedding, and gradients of the same will not be passed or be computed
        self.hidden_size = hidden_size
        self.lstm = LSTM(em_dim, hidden_size)

    def forward(self, x):
        batch_size, in_len = x.size()
        h = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=torch.float32)
        c = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=torch.float32)
        outputs=list()
        for t in range(in_len):
            x_t = self.embedd(x[:,t])
            h,c = self.lstm(x_t, c, h)
            outputs.append(h.unsqueeze(1))

        return torch.cat(outputs, dim=1)

class Decoder(nn.Module):
    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.cell = LSTM(hidden_size, hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, encoder_out):
        batch_size, in_len, hidden_size = encoder_out.size()
        h = torch.zeros(batch_size, hidden_size, device=encoder_out.device, dtype=torch.float32)
        c = torch.zeros(batch_size, hidden_size, device=encoder_out.device, dtype=torch.float32)
        outputs=list()
        for t in range(in_len):
            h, c = self.cell(encoder_out[:,t], c, h)
            logits = self.fc(h)
            outputs.append(logits.unsqueeze(1))
        return torch.cat(outputs, dim=1)

class Enco_Deco(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
    def forward(self, sent):
        enc_out = self.encoder(sent)
        return self.decoder(enc_out)

hidden_size = 128
encoder = Encoder(embedding_matrix, hidden_size)
decoder = Decoder(hidden_size, len(tagtoind))
model = Enco_Deco(encoder, decoder)

criterion = nn.CrossEntropyLoss(ignore_index=-1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
print("Embedding weight dtype:", encoder.embedd.weight.dtype)
#print("Sample input dtype:", train_loader[0].dtype)
#print("Hidden init dtype:", torch.zeros(1).dtype)
epochs = 30
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for x,y  in train_loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits.view(-1, len(tagtoind)), y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print("epoch %d, loss %f" % (epoch+1,total_loss/len(train_loader)))

model.eval()
total_loss = 0
y_pred = []
y_og = []
correct, total = 0, 0
for x,y in test_loader:
    probs = model(x)
    preds = probs.argmax(-1)      # [batch_size, seq_len]
    mask = y != -1
    y_pred.extend(preds[mask].tolist())
    y_og.extend(y[mask].tolist())
    correct += (preds[mask] == y[mask]).sum().item()
    total += mask.sum().item()
print(f"Test Accuracy: {correct/total:.4f}")

print(classification_report(y_og, y_pred, target_names=tags))

cm = confusion_matrix(y_og, y_pred, labels=range(len(tags)))
print(f"Confusion matrix : \n {cm}")
cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=tags)  # Adjust labels as needed
cm_display.plot()
plt.show()

print(f"Recall: \n {recall_score(y_og, y_pred, average='weighted')}")
print(f"Precision: \n {precision_score(y_og, y_pred, average='weighted')}")
print(f"F1-score: \n {f1_score(y_og, y_pred, average='weighted')}")