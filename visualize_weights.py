import torch
import matplotlib.pyplot as plt
from train import MLP

model = MLP()
model.load_state_dict(torch.load('mlp_eurosat.pth', map_location='cpu'))
weight = model.fc1.weight.data

plt.figure(figsize=(16, 16))
for i in range(64):
    w = weight[i].view(64,64,3)
    w = (w - w.min()) / (w.max() - w.min())
    plt.subplot(8,8,i+1)
    plt.imshow(w)
    plt.axis('off')
plt.savefig('results/weight_visualize.png')
plt.close()