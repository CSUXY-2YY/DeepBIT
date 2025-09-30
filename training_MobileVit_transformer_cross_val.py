# %%
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torch.nn import functional as F
import torch.nn as nn
import torchvision.transforms as transforms
import torch.optim as optim
from torch.autograd import Function
from torch.optim.lr_scheduler import StepLR
from torchvision import models
from torchvision import utils
from matplotlib import pyplot as plt
from torchvision import datasets, models, transforms
import pandas as pd
from PIL import Image
import timm

from sklearn.model_selection import KFold
from sklearn.metrics import roc_curve, auc
import numpy as np
import matplotlib.pyplot as plt

# %%
class MultiDataset(Dataset):
    """Face Landmarks dataset."""

    def __init__(self, csv_file, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_folder = '/public/home/hxu6/projects/medical_image/wang_hua/bone/'
        img_name = (self.data_frame.iloc[idx, 0])
        # image = Image.open(img_name).convert('RGB')
        image = Image.open(img_folder + img_name).convert('RGB')
        #7 for 1st level label
        y = self.data_frame.iloc[idx,5]    
        age = self.data_frame.iloc[idx, 1]
        gender = self.data_frame.iloc[idx, 2]
        
        if self.transform:
            image = self.transform(image)

        return image, y, age, gender, img_name

# %%
normalize = transforms.Normalize(mean=[0.5115, 0.5115, 0.5115],
                                  std=[0.1316, 0.1316, 0.1316])

# train_data_transforms = transforms.Compose([
#         transforms.Resize((224,224)),
#         transforms.RandomHorizontalFlip(),
#         transforms.RandomVerticalFlip(),
#         transforms.ToTensor(),normalize])

# val_test_data_transforms = transforms.Compose([
#         transforms.Resize((224,224)),
#         #transforms.CenterCrop(224),
#         transforms.ToTensor(),normalize])

train_data_transforms = transforms.Compose([
        transforms.Resize((256, 256)),        # MobileViT推荐输入尺寸
        transforms.RandomCrop(224),           # 随机裁剪增强
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(), normalize])

val_test_data_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),          # 中心裁剪
        transforms.ToTensor(), normalize])

# %%
prddir = '/public/home/hxu6/projects/medical_image/wang_hua/data_202502/mobileVit_cv/'
if not os.path.exists(prddir):
    os.makedirs(prddir)

# %%
def train_model(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    for inputs, labels, _, _, _ in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        running_corrects += torch.sum(preds == labels.data)

    return running_loss / len(train_loader), running_corrects.double() / len(train_loader.dataset)

# %%
def validate_model(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    all_outputs = []
    all_labels = []
    all_paths = []  
    softM = torch.nn.Softmax(1)
    with torch.no_grad():
        for inputs, labels, _, _, img_name in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)
            all_outputs.extend(softM(outputs).data.detach().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_paths.extend(img_name) 
    # return running_loss / len(val_loader), np.array(all_outputs), np.array(all_labels), all_paths
    return running_loss / len(val_loader), running_corrects.double() / len(val_loader.dataset), np.array(all_outputs), np.array(all_labels), all_paths

# %%
def cross_validation(dataset, n_splits=5, epochs=30):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=202505)
    fold_results = []

    all_predictions = []  # 保存所有预测结果
    all_labels = []       # 保存所有真实标签
    all_paths = []        # 保存所有样本路径

    criterion = nn.CrossEntropyLoss()
    lr = 0.0005
    gamma = 0.3
    seed = 42
    weight_decay = 0.0001
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
        print(f"Fold {fold + 1}")
        
        # 训练集使用增强后的数据
        train_subsampler = Subset(dataset, train_idx)
        train_loader = DataLoader(train_subsampler, batch_size=96, shuffle=True)

        # 验证集使用未增强的数据
        val_subsampler = Subset(dataset, val_idx)
        val_subsampler.dataset.transform = val_test_data_transforms  # 修改验证集的预处理
        val_loader = DataLoader(val_subsampler, batch_size=16, shuffle=False)

        file = r'/public/home/hxu6/projects/medical_image/wang_hua/proj2/model/pretrained/mobileVIT/pytorch_model.bin'
        NUM_FINETUNE_CLASSES = 2
        model = timm.create_model('mobilevit_s.cvnets_in1k', pretrained=True,
                                num_classes=NUM_FINETUNE_CLASSES,
                                pretrained_cfg_overlay=dict(file=file))
        
        device = torch.device("cuda:1")

        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay = weight_decay)
        scheduler = StepLR(optimizer, step_size=5, gamma=gamma)
        
        model.to(device)

        for epoch in range(epochs):
            train_loss, train_acc = train_model(model, train_loader, criterion, optimizer, device)
            # val_loss, val_acc, outputs, labels = validate_model(model, val_loader, criterion, device)
            val_loss, val_acc, outputs, labels, paths = validate_model(model, val_loader, criterion, device)
            print(f"Epoch {epoch + 1}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        fold_results.append((outputs, labels))
        all_predictions.extend(outputs)
        all_labels.extend(labels)
        all_paths.extend(paths)
    
    # 将结果保存到 CSV 文件
    results_df = pd.DataFrame({
        'path': all_paths,
        'prediction': all_predictions,
        'label': all_labels
    })
    results_df.to_csv(prddir + 'predictions.csv', index=False)
    
    return fold_results

# %%
def plot_roc_curve(fold, fold_results):
    # figure, ax = plt.subplots
    plt.figure()
    for i, (outputs, labels) in enumerate(fold_results):
        fpr, tpr, _ = roc_curve(labels, outputs[:,1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'Fold {i + 1} (AUC = {roc_auc:.4f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.savefig(fold + '/cv5_roc.png', dpi=300, bbox_inches = 'tight')
    plt.show()

# %%
data_folder = '/public/home/hxu6/projects/medical_image/wang_hua/bone/Gan_labels/'
image_datasets = MultiDataset(csv_file = data_folder + 'train.csv',transform = train_data_transforms)

# %%
fold_results = cross_validation(image_datasets)

# %%
plot_roc_curve(prddir, fold_results)



