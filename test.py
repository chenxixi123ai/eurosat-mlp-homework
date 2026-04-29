import torch
from train import MLP, val_loader

model = MLP()
model.load_state_dict(torch.load('mlp_eurosat.pth', map_location='cpu'))
model.eval()

correct, total = 0,0
with torch.no_grad():
    for imgs, labels in val_loader:
        outputs = model(imgs)
        correct += (outputs.argmax(1)==labels).sum().item()
        total += labels.size(0)

print(f"Val Accuracy: {correct/total:.4f}")