import argparse, torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForTokenClassification
from src.dataset import PIIDataset
from src.labels import LABEL_LIST

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training on: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForTokenClassification.from_pretrained("distilbert-base-uncased", num_labels=len(LABEL_LIST)).to(device)
    
    train_loader = DataLoader(PIIDataset("data/train.jsonl", tokenizer), batch_size=16, shuffle=True)
    optim = AdamW(model.parameters(), lr=5e-5)

    model.train()
    for epoch in range(3): # 3 Epochs
        total_loss = 0
        for batch in train_loader:
            optim.zero_grad()
            
            # --- FIXED SECTION START ---
            # Unpack the batch (inputs dictionary is index 0, labels is index 1)
            inputs = batch[0]
            labels = batch[1].to(device)
            
            # Move input tensors to GPU
            input_ids = inputs['input_ids'].to(device)
            attention_mask = inputs['attention_mask'].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            # --- FIXED SECTION END ---
            
            outputs.loss.backward()
            optim.step()
            total_loss += outputs.loss.item()
            
        print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")

    model.save_pretrained("out")
    tokenizer.save_pretrained("out")
    print("✅ Model Saved to out/")

if __name__ == "__main__":
    train()
