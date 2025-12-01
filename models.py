import torch.nn as nn
from torchvision.models import alexnet, resnet18, mobilenet_v2
from torchvision.models import AlexNet_Weights, ResNet18_Weights, MobileNet_V2_Weights

def get_model(model_name, num_classes=10):
    if model_name == 'AlexNet':
        model = alexnet(weights=AlexNet_Weights.DEFAULT)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == 'ResNet18':
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'MobileNetV2':
        model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Modelo {model_name} não suportado.")
    return model
