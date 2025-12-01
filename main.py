import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Evita problemas de GUI
import matplotlib.pyplot as plt

from datasets import get_data_loaders
from models import get_model
from train import train_model
from utils import analyze_model

# Criar pasta results se não existir
if not os.path.exists("results"):
    os.makedirs("results")
    print("Pasta 'results/' criada!")

datasets_list = ['MNIST', 'FashionMNIST', 'CIFAR10']
models_list = ['AlexNet', 'ResNet18', 'MobileNetV2']

results = []

# Loop por datasets e modelos
for dataset_name in datasets_list:
    print(f"\n--- Dataset: {dataset_name} ---")
    train_loader, test_loader = get_data_loaders(dataset_name)

    for model_name in models_list:
        print(f"\n>> Treinando modelo: {model_name}")
        model = get_model(model_name)
        model, acc, prec, rec, f1, inference_time = train_model(
            model, train_loader, test_loader, epochs=2
        )
        analyze_model(model)

        results.append({
            'Dataset': dataset_name,
            'Model': model_name,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1-score': round(f1, 4),
            'Inference Time (s)': round(inference_time, 2)
        })

# Salvar resultados em CSV
df_results = pd.DataFrame(results)
csv_path = 'results/final_results.csv'
df_results.to_csv(csv_path, index=False)
print(f"\n✅ Tabela salva em '{csv_path}'")

# Gerar gráficos automáticos
for metric in ['Accuracy', 'F1-score', 'Inference Time (s)']:
    plt.figure(figsize=(10, 6))
    for dataset_name in datasets_list:
        subset = df_results[df_results['Dataset'] == dataset_name]
        plt.bar(subset['Model'] + " (" + dataset_name + ")", subset[metric])
    plt.title(f'Comparação de {metric} por modelo e dataset')
    plt.ylabel(metric)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'results/{metric.replace(" ", "_")}_comparison.png')
    plt.close()
    print(f"✅ Gráfico de {metric} salvo em 'results/{metric.replace(' ', '_')}_comparison.png'")
