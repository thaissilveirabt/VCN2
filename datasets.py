import torch
from torchvision import datasets, transforms

def get_data_loaders(dataset_name, batch_size=64):
    # Transform para modelos pré-treinados (3 canais, 224x224)
    transform_rgb = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),  # garante 3 canais
        transforms.ToTensor()
    ])
    
    # Transform para CIFAR10 (já tem 3 canais)
    transform_cifar = transforms.Compose([
        transforms.Resize((224, 224)),  # padroniza tamanho
        transforms.ToTensor()
    ])
    
    if dataset_name == 'MNIST':
        train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform_rgb)
        test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform_rgb)
    elif dataset_name == 'FashionMNIST':
        train_set = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform_rgb)
        test_set = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform_rgb)
    elif dataset_name == 'CIFAR10':
        train_set = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_cifar)
        test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_cifar)
    else:
        raise ValueError(f"Dataset {dataset_name} não suportado.")

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
