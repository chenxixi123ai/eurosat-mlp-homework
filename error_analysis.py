import torch
import matplotlib.pyplot as plt
from train import MLP, val_loader, dataset

model = MLP()
model.load_state_dict(torch.load('mlp_eurosat.pth', map_location='cpu'))
model.eval()

class_names = dataset.classes
error_images = []
preds_list = []
labels_list = []

with torch.no_grad():
    for imgs, labels in val_loader:
        outputs = model(imgs)
        preds = outputs.argmax(1)
        for img, p, l in zip(imgs, preds, labels):
            if p != l:
                error_images.append(img)
                preds_list.append(p.item())
                labels_list.append(l.item())
                if len(error_images) >= 8:
                    break
        if len(error_images) >= 8:
            break

plt.figure(figsize=(16,8))
for i in range(8):
    img = error_images[i].permute(1,2,0)
    img = (img - img.min())/(img.max()-img.min())
    plt.subplot(2,4,i+1)
    plt.imshow(img)
    plt.title(f'True:{class_names[labels_list[i]]}\nPred:{class_names[preds_list[i]]}')
    plt.axis('off')
plt.tight_layout()
plt.savefig('results/error_analysis.png')
plt.close()