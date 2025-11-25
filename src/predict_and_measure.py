import torch, json, time, numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification
from src.labels import id2label

def run():
    # 1. PREDICT
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained("out")
    model = AutoModelForTokenClassification.from_pretrained("out").to(device)
    
    data = [json.loads(line) for line in open("data/dev.jsonl")]
    print(f"Predicting on {len(data)} examples...")
    
    correct = 0
    total = 0
    
    for item in data:
        inputs = tokenizer(item['text'], return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        preds = torch.argmax(outputs.logits, dim=-1)[0].cpu().numpy()
        
        # Simple accuracy check (checking if we found ANY entities)
        if any(id2label[p] != "O" for p in preds):
            correct += 1
        total += 1
            
    print(f"Simple Entity Hit Rate: {correct/total:.2f}")

    # 2. LATENCY (Must be on CPU with Quantization)
    print("\n--- MEASURING LATENCY (Quantized CPU) ---")
    cpu_device = torch.device("cpu")
    model.to(cpu_device)
    
    # Quantize
    model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    
    dummy_input = tokenizer("my email is john at gmail dot com", return_tensors="pt").to(cpu_device)
    
    # Warmup
    for _ in range(10): _ = model(**dummy_input)
    
    # Measure
    times = []
    for _ in range(100):
        t0 = time.time()
        _ = model(**dummy_input)
        times.append((time.time() - t0) * 1000)
        
    p95 = np.percentile(times, 95)
    print(f"⏱️ p95 Latency: {p95:.2f} ms")
    if p95 <= 20: print("✅ PASSED: Under 20ms!")
    else: print("⚠️ WARNING: Over 20ms")

if __name__ == "__main__":
    run()
