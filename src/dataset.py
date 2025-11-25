import json
import torch
from torch.utils.data import Dataset
from src.labels import label2id
class PIIDataset(Dataset):
 def __init__(self,p,t,m=128):
  self.d=[json.loads(l) for l in open(p)];self.t=t;self.m=m
 def __len__(self):return len(self.d)
 def __getitem__(self,i):
  item=self.d[i];enc=self.t(item["text"],return_offsets_mapping=True,padding="max_length",truncation=True,max_length=self.m,return_tensors="pt")
  off=enc["offset_mapping"][0];lbl=[0]*len(off)
  for e in item["entities"]:
   for j,(s,en) in enumerate(off):
    if s==en:continue
    if s>=e["start"] and en<=e["end"]:
     lbl[j]=label2id[f"B-{e["label"]}"] if s==e["start"] else label2id[f"I-{e["label"]}"]
  return {k:v.squeeze() for k,v in enc.items() if k!="offset_mapping"},torch.tensor(lbl)