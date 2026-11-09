import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import medmnist
from medmnist import DermaMNIST
import os


def get_dataloaders(batch_size=32, download=True):
    info = medmnist.INFO['dermamnist']

    data_dir = os.path.join(os.getcwd(), '.medmnist')
    os.makedirs(data_dir, exist_ok=True)

    transform = transforms.ToTensor()

    print("Begin Downloading Datasets.")
    train_dataset = DermaMNIST(split='train', download=download, root=data_dir, transform=transform)
    print(train_dataset.root)
    val_dataset = DermaMNIST(split='val', download=download, root=data_dir, transform=transform)
    test_dataset = DermaMNIST(split='test', download=download, root=data_dir, transform=transform)
    print("Dataset download completed.")

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, info

def get_train_dataset(download=True):
    data_dir = os.path.join(os.getcwd(), '.medmnist')
    os.makedirs(data_dir, exist_ok=True)

    return DermaMNIST(split='train',
        download=download,
        root=data_dir,
        transform=transforms.ToTensor()
    )
