Aluna: Thais Silveira

Image Classification Project
Descrição do Projeto
Este projeto implementa um pipeline completo de classificação de imagens utilizando redes neurais convolucionais pré-treinadas (AlexNet, ResNet18 e MobileNetV2) sobre bases de dados clássicas: MNIST, Fashion-MNIST e CIFAR-10. O objetivo é comparar desempenho, eficiência computacional e capacidade de generalização de diferentes arquiteturas de CNN.
Funcionalidades
Treinamento e avaliação automática de múltiplos modelos sobre diferentes datasets.
Transformação de datasets para compatibilidade com modelos pré-treinados (conversão para 3 canais e redimensionamento para 224x224).
Cálculo de métricas completas:
Acurácia (Accuracy)
Precisão (Precision)
Recall
F1-score
Tempo de inferência
Geração de gráficos automáticos comparando desempenho de cada modelo e dataset.
Armazenamento de resultados em results/final_results.csv e gráficos em results/.
Análise do modelo com resumo de parâmetros utilizando torchinfo.
Dificuldades Encontradas
Compatibilidade de canais de entrada: Modelos pré-treinados como AlexNet esperam imagens RGB (3 canais), enquanto MNIST e Fashion-MNIST são grayscale (1 canal). Foi necessário converter as imagens para 3 canais.
Redimensionamento de imagens: Modelos como AlexNet e ResNet exigem 224x224, então todas as imagens precisaram ser redimensionadas, incluindo datasets originalmente pequenos (28x28).
Gerenciamento de ambiente Python no MacOS: Para evitar erros com pacotes e permissões, foi necessário criar ambiente virtual (venv) e instalar dependências localmente.
Treinamento e inferência demorados: Redes convolucionais pré-treinadas são pesadas; para acelerar testes, a versão final roda apenas 2 epochs por modelo.
Padronização de métricas: Cada dataset tem classes diferentes e dimensões distintas, exigindo ajustes na avaliação e normalização dos resultados.
