# 🐶 Classificador de Raças Caninas com CNN

Este projeto implementa um classificador de raças de cães usando redes neurais convolucionais (CNN) com TensorFlow/Keras. O sistema é capaz de identificar automaticamente a raça de cães a partir de imagens com alta acurácia, utilizando transfer learning e técnicas modernas de deep learning.

## 🎯 Objetivos

- **Identificação Automática**: Reconhecer a raça do cão em tempo real com alta acurácia
- **Arquitetura Flexível**: Suporte a transfer learning e CNN customizada
- **Fácil Uso**: Interface simples para treinamento e predição
- **Escalabilidade**: Preparado para diferentes tamanhos de dataset
- **Base para Futuras Funcionalidades**: Recomendação de cuidados e comportamento por raça

## 📁 Estrutura do Projeto

```
dog_breed_cnn/
├── data/                 # Imagens organizadas por pasta de raça
│   ├── train/           # Dados de treinamento
│   └── validation/      # Dados de validação
├── models/
│   └── cnn_dog_breed.h5 # Modelo treinado
├── logs/                # Logs e visualizações
├── src/
│   ├── train.py         # Script principal de treino
│   ├── model.py         # CNN customizada
│   ├── utils.py         # Funções auxiliares
│   └── predict.py       # Script de predição
├── requirements.txt
└── README.md
```

## 🚀 Instalação

### 1. Clone o repositório
```bash
git clone <repository-url>
cd dog_breed_cnn
```

### 2. Crie um ambiente virtual (recomendado)
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows
```

### 3. Instale as dependências
```bash
pip install -r requirements.txt
```

### 4. Teste a instalação
```bash
cd src
python test_basic.py
```

**⚠️ Problema Conhecido**: Se você encontrar um "segmentation fault" ao importar TensorFlow, veja o [Guia de Solução de Problemas](TROUBLESHOOTING.md) para resolver.

## 📊 Preparação dos Dados

### Estrutura de Pastas
Organize suas imagens da seguinte forma:
```
data/
├── train/
│   ├── golden_retriever/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   ├── labrador/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── ...
└── validation/
    ├── golden_retriever/
    │   ├── img1.jpg
    │   ├── img2.jpg
    │   └── ...
    ├── labrador/
    │   ├── img1.jpg
    │   ├── img2.jpg
    │   └── ...
    └── ...
```

### Recomendações para o Dataset
- **Mínimo**: 50 imagens por raça
- **Recomendado**: 200+ imagens por raça
- **Formatos suportados**: JPG, JPEG, PNG
- **Tamanho**: As imagens serão redimensionadas automaticamente para 224x224

### Dataset de Referência
> **Stanford Dogs Dataset**  
> http://vision.stanford.edu/aditya86/ImageNetDogs/  
> 120 classes de raças com imagens anotadas.

## 🧠 Arquitetura do Modelo

### DogBreedCNN (Transfer Learning)
- **Backbone**: ResNet50V2 ou EfficientNetB0
- **Camadas de classificação**: Dense + Dropout + BatchNorm
- **Pré-processamento**: Automático baseado no backbone
- **Vantagens**: Alta acurácia, treinamento rápido, boa generalização

### SimpleDogBreedCNN (CNN Simples)
- **Arquitetura**: 4 blocos Conv2D + MaxPooling + BatchNorm
- **Camadas densas**: 512 → 256 → num_classes
- **Dropout**: 0.5 para regularização
- **Vantagens**: Leve, ideal para dispositivos móveis, treinamento do zero

### Comparação com Arquitetura Original
A CNN original foi construída do zero com:
- `Conv2D + MaxPooling` (3 blocos)
- `Flatten + Dense + Dropout`
- `Dense` final com softmax

### 🧮 Configuração de Neurônios

#### DogBreedCNN (Transfer Learning)
```python
# Backbone (ResNet50V2 pré-treinado)
self.base_model = ResNet50V2(include_top=False, weights='imagenet')

# Camadas de classificação
self.dense1 = layers.Dense(512, activation='relu')      # 512 neurônios
self.dense2 = layers.Dense(256, activation='relu')      # 256 neurônios  
self.output_layer = layers.Dense(num_classes, activation='softmax')  # 120 neurônios
```

**Total de neurônios nas camadas densas: 512 + 256 + 120 = 888 neurônios**

#### SimpleDogBreedCNN (CNN Simples)
```python
# Camadas convolucionais
self.conv1 = layers.Conv2D(32, (3, 3))    # 32 filtros
self.conv2 = layers.Conv2D(64, (3, 3))     # 64 filtros
self.conv3 = layers.Conv2D(128, (3, 3))    # 128 filtros
self.conv4 = layers.Conv2D(256, (3, 3))    # 256 filtros

# Camadas densas
self.dense1 = layers.Dense(512, activation='relu')      # 512 neurônios
self.dense2 = layers.Dense(256, activation='relu')      # 256 neurônios
self.output_layer = layers.Dense(num_classes, activation='softmax')  # 120 neurônios
```

**Total de neurônios nas camadas densas: 512 + 256 + 120 = 888 neurônios**

### 🎯 Seleção Automática de Arquitetura

O sistema escolhe automaticamente a arquitetura baseado na quantidade de dados:

- **Muitos dados (≥10 imagens/raça)** → DogBreedCNN (888 neurônios + backbone ResNet50V2)
- **Poucos dados (<10 imagens/raça)** → SimpleDogBreedCNN (888 neurônios + camadas conv)

**Ambas as arquiteturas têm exatamente 888 neurônios nas camadas densas!** 🎯

### 🎯 Análise Detalhada por Cenário

#### **Cenário BALANCED (Equilíbrio entre velocidade e acurácia)**
```python
# Configuração do cenário BALANCED
{
  "model_type": "auto",           # Seleção automática
  "batch_size": 32,
  "img_size": 224,                # 224x224 pixels
  "epochs": 30,                   # 30 épocas
  "expected_accuracy": 88.0,      # 88% acurácia esperada
  "min_images_per_class": 10,     # Mínimo 10 imagens por raça
  "max_images_per_class": 150     # Máximo 150 imagens por raça
}
```

**🧠 Arquitetura Selecionada Automaticamente:**
- **Modelo**: `DogBreedCNN` (transfer learning)
- **Motivo**: Dados suficientes para transfer learning (≥10 imagens/raça)
- **Backbone**: ResNet50V2 pré-treinado (congelado)
- **Total de Classes**: 119 raças

**🧮 Neurônios Utilizados no Cenário BALANCED:**
```python
# Camadas densas (fully connected)
dense: 512 neurônios      # Conecta backbone às camadas de classificação
dense_1: 256 neurônios    # Camada intermediária para redução dimensional
dense_2: 119 neurônios    # Camada de saída (uma para cada raça)

# TOTAL: 887 neurônios nas camadas densas
```

**📊 Estrutura Completa do Modelo:**
1. **ResNet50V2** (backbone pré-treinado, congelado)
   - **Parâmetros**: 23,564,800 (89.89 MB)
   - **Output**: 7×7×2048 features
2. **Global Average Pooling** → 2048 features
3. **Camadas de Classificação** (treináveis):
   - Dropout → Dense(512) → BatchNorm → Dropout
   - Dense(256) → BatchNorm → Dropout  
   - Dense(119) → Saída final
4. **Parâmetros Treináveis**: 1,214,071 (apenas camadas de classificação)

**⚡ Vantagens do Cenário BALANCED:**
- **Equilíbrio**: Velocidade vs. acurácia
- **Eficiência**: Backbone congelado + camadas treináveis
- **Escalabilidade**: Suporta até 150 imagens por raça
- **Performance**: 30 épocas para convergência otimizada

## 🏋️ Treinamento

### Treinamento Básico
```bash
cd src
python train.py
```

### 🎛️ Sistema de Configuração Avançado

O projeto inclui um sistema completo de configuração para controlar cenários de treinamento:

#### **Arquivo de Configuração (`config.json`)**
```json
{
  "training_config": {
    "model_type": "auto",
    "batch_size": 32,
    "img_size": 224,
    "epochs": 50,
    "expected_accuracy": 88.0
  },
  "scenarios": {
    "fast_test": {
      "description": "Teste rápido para desenvolvimento",
      "model_type": "SimpleDogBreedCNN",
      "batch_size": 16,
      "img_size": 128,
      "epochs": 20,
      "expected_accuracy": 75.0
    }
  }
}
```

#### **Gerenciador de Configuração**
```bash
cd src
python config_manager.py
```

**Funcionalidades:**
- ✅ **Cenários pré-definidos**: fast_test, balanced, high_accuracy, production
- ✅ **Configuração interativa**: Interface para ajustar parâmetros
- ✅ **Estimativa de tempo**: Cálculo automático baseado no dataset
- ✅ **Salvamento de configurações**: Persistência das configurações

#### **Treinamento com Configuração**
```bash
# Modo interativo
python train_with_config.py --interactive

# Cenário específico
python train_with_config.py --scenario fast_test

# Cenário BALANCED (recomendado para equilíbrio)
python train_with_config.py --scenario balanced

# Mostrar configuração atual
python train_with_config.py --show-config

# Estimar tempo
python train_with_config.py --estimate-time
```

#### **Cenários Disponíveis**

| Cenário | Modelo | Batch Size | Imagem | Épocas | Tempo | Acurácia | Máx. Imagens/Classe | Neurônios |
|---------|--------|------------|--------|--------|-------|----------|-------------------|-----------|
| **fast_test** | SimpleDogBreedCNN | 16 | 128x128 | 20 | ~7h | 75% | 50 | 888 |
| **balanced** | **auto** → **DogBreedCNN** | **32** | **224x224** | **30** | **~11h** | **88%** | **150** | **887** |
| **high_accuracy** | DogBreedCNN | 32 | 224x224 | 50 | ~13h | 92% | 200 | 887 |
| **production** | DogBreedCNN | 64 | 224x224 | 100 | ~25h | 95% | 300 | 887 |

**📝 Nota sobre Neurônios:**
- **SimpleDogBreedCNN**: 888 neurônios (120 classes padrão)
- **DogBreedCNN**: 887 neurônios (119 classes no dataset atual)
- **Diferença**: Varia conforme o número de classes no dataset

#### **📊 Parâmetros de Controle de Imagens**

**`min_images_per_class` vs `max_images_per_class`:**

- **`min_images_per_class`**: **Critério para escolha do modelo**
  - Se < 10 imagens/raça → Usa SimpleDogBreedCNN
  - Se ≥ 10 imagens/raça → Usa DogBreedCNN (transfer learning)
  - **Não limita** a quantidade de imagens lidas

- **`max_images_per_class`**: **Limita quantidade de imagens por diretório**
  - Se uma raça tem 250 imagens e limite é 200 → Usa apenas 200 imagens
  - Seleção **aleatória** das imagens
  - **Acelera treinamento** e **reduz memória**
  - **Controla balanceamento** do dataset

**Exemplo prático:**
```
Raça "Golden Retriever" tem 250 imagens:
- min_images_per_class = 10 → ✅ Usa DogBreedCNN (≥ 10)
- max_images_per_class = 200 → Usa apenas 200 imagens (aleatórias)
```

### Demonstração Simplificada
Se você estiver enfrentando problemas com TensorFlow, pode usar a versão simplificada:
```bash
cd src
python simple_demo.py
```

Esta versão demonstra o conceito básico sem usar TensorFlow.

### Configurações Personalizadas
Você pode modificar os parâmetros no arquivo `train.py`:

```python
# Configurações principais
IMG_SIZE = 224          # Tamanho das imagens
BATCH_SIZE = 32         # Tamanho do batch
EPOCHS = 50             # Número de épocas
LEARNING_RATE = 0.001   # Taxa de aprendizado
```

### Hiperparâmetros Padrão
- **Tamanho de imagem**: 224x224
- **Batch size**: 32
- **Épocas**: 50 (com early stopping)
- **Otimizador**: Adam
- **Loss**: Categorical Crossentropy
- **Métrica**: Accuracy

### ⏱️ Análise de Tempo de Treinamento

#### 📊 Estatísticas do Dataset Atual
- **Total de imagens**: 20.580 arquivos
- **Número de raças**: 120 classes
- **Tamanho total**: 741.7 MB
- **Média por raça**: ~171 imagens por raça
- **Hardware**: CPU (MacBook) / GPU (se disponível)

#### 🧮 Cálculos de Tempo - DogBreedCNN

**Passos por época:**
```
20.580 imagens ÷ 32 batch_size = 643 passos/época
```

**Tempo estimado por época (CPU):**
- **ResNet50V2**: ~2-3 segundos/passo (CPU)
- **Tempo por época**: 643 × 2.5s = ~27 minutos

**Tempo total estimado:**
- **50 épocas**: 27 min × 50 = ~22.5 horas
- **Com early stopping** (típico 15-25 épocas): ~7-11 horas

#### ⏱️ O que é "Tempo por Época"?

**Definição:** "Tempo por época" é o tempo que a rede neural leva para processar **todos os dados de treinamento uma vez**.

##### 🔄 Como Funciona o Treinamento:

**1. Época (Epoch):**
- Uma **época** = processar todas as 20.580 imagens uma vez
- A rede neural vê cada imagem, faz predição, calcula erro e ajusta os pesos
- Depois passa para a próxima imagem até processar todas

**2. Passos (Steps):**
```
20.580 imagens ÷ 32 (batch_size) = 643 passos por época
```
- **Passo 1**: Processa imagens 1-32
- **Passo 2**: Processa imagens 33-64
- **Passo 3**: Processa imagens 65-96
- ...
- **Passo 643**: Processa as últimas imagens

**3. Tempo por Passo:**
- **ResNet50V2**: ~2-3 segundos por passo (CPU)
- **643 passos × 2.5 segundos = ~27 minutos por época**

##### 📊 Exemplo Prático:

```
Época 1: 27 minutos (processa todas as 20.580 imagens)
Época 2: 27 minutos (processa todas as 20.580 imagens novamente)
Época 3: 27 minutos (processa todas as 20.580 imagens novamente)
...
Época 25: 27 minutos (última época)
```

##### 🎯 Por que Múltiplas Épocas?

1. **Primeira época**: Rede aprende padrões básicos
2. **Segunda época**: Refina o aprendizado
3. **Terceira época**: Melhora ainda mais
4. **...**
5. **Época 25**: Rede otimizada

##### ⚡ Analogia Simples:

Imagine que você está estudando para uma prova:

- **Uma época** = ler todo o livro uma vez
- **Tempo por época** = tempo para ler todo o livro
- **Múltiplas épocas** = ler o livro várias vezes para memorizar melhor

##### 🎯 No Nosso Projeto:

- **20.580 imagens** = "livro" com 20.580 páginas
- **27 minutos** = tempo para "ler" todas as imagens
- **25 épocas** = "ler" o livro 25 vezes
- **Total**: 27 min × 25 = 11.25 horas

##### 💡 Por que é Importante?

1. **Planejamento**: Saber quanto tempo cada época leva
2. **Otimização**: Ajustar batch_size para acelerar
3. **Monitoramento**: Acompanhar progresso em tempo real
4. **Estimativas**: Calcular tempo total de treinamento

##### 🚀 Dicas de Otimização:

- **Batch size maior** = menos passos = mais rápido
- **GPU** = muito mais rápido que CPU
- **Early stopping** = para quando não melhora mais
- **Imagens menores** = processamento mais rápido

**Resumo**: "Tempo por época" é quanto tempo leva para a rede neural "estudar" todas as imagens uma vez! 📖⏰

#### 📈 Estimativas Realistas

**Cenário Otimista (Early Stopping):**
- **15-20 épocas**: 6.5-9 horas
- **Melhor acurácia**: 85-90%

**Cenário Pessimista (50 épocas):**
- **50 épocas**: 22-25 horas
- **Melhor acurácia**: 90-95%

**Cenário Realista (Médio):**
- **25-30 épocas**: 11-13.5 horas
- **Melhor acurácia**: 88-92%

#### ⚡ Otimizações para Reduzir Tempo

1. **Reduzir batch size**: 32 → 16 (mais rápido, menos memória)
2. **Reduzir tamanho de imagem**: 224 → 128 (4x mais rápido)
3. **Usar SimpleDogBreedCNN**: 2-3x mais rápido que ResNet50V2
4. **Reduzir épocas**: 50 → 20-30

#### 🚀 Estimativas com Otimizações

**SimpleDogBreedCNN (CNN Simples):**
- **Tempo por época**: ~8-10 minutos
- **Total (25 épocas)**: 3.5-4 horas

**DogBreedCNN com imagens menores:**
- **Tempo por época**: ~15-18 minutos
- **Total (25 épocas)**: 6-7.5 horas

#### 💡 Recomendações

1. **Para teste rápido**: Use SimpleDogBreedCNN (3-4 horas)
2. **Para melhor acurácia**: Use DogBreedCNN (11-13 horas)
3. **Para produção**: Considere usar GPU ou cloud computing
4. **Para desenvolvimento**: Use early stopping para parar quando convergir

#### 🎯 Resumo Final

**Com 20.580 imagens e DogBreedCNN:**
- **Tempo estimado**: 11-13 horas (cenário realista)
- **Acurácia esperada**: 88-92%
- **Hardware**: CPU MacBook (sem GPU)

O treinamento é viável, mas considere usar GPU para acelerar significativamente! 🚀

### Fine-tuning
Para fazer fine-tuning do modelo:

```python
# No arquivo train.py, após criar o modelo:
model.unfreeze_backbone(num_layers=10)  # Descongela as últimas 10 camadas
```

## 📈 Monitoramento

Durante o treinamento, o sistema gera:

### Logs Salvos
- `training_history.png`: Gráficos de acurácia e loss
- `confusion_matrix.png`: Matriz de confusão
- `model_info.txt`: Informações do modelo
- `breed_classes.txt`: Mapeamento de classes

### Callbacks Automáticos
- **ModelCheckpoint**: Salva o melhor modelo
- **EarlyStopping**: Para o treinamento se não houver melhoria
- **ReduceLROnPlateau**: Reduz learning rate automaticamente

## 🔍 Predição

### Predição de Imagem Única
```bash
cd src
python predict.py path/to/image.jpg
```

### Predição via Código
```python
from src.utils import predict_breed
from tensorflow.keras.models import load_model

# Carregar modelo
model = load_model('../models/cnn_dog_breed.h5')

# Carregar classes
with open('../logs/breed_classes.txt', 'r') as f:
    class_names = [line.split(': ')[1].strip() for line in f]

# Fazer predição
predictions = predict_breed(model, 'path/to/image.jpg', class_names, top_k=5)
for breed, prob in predictions:
    print(f"{breed}: {prob:.3f}")
```

### Visualização de Predições
```python
from src.utils import visualize_predictions

image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']
visualize_predictions(model, image_paths, class_names, '../logs')
```

## 📊 Análise do Dataset

```python
from src.utils import analyze_dataset

# Analisar dataset de treino
stats = analyze_dataset('../data/train')
```

## 🎯 Cenário BALANCED - Guia Completo

### **⭐ Por que escolher o Cenário BALANCED?**

O cenário **BALANCED** é a **configuração recomendada** para a maioria dos usuários, pois oferece o **equilíbrio perfeito** entre:

- **⚡ Velocidade**: 30 épocas (não muito longo)
- **🎯 Acurácia**: 88% esperada (excelente para produção)
- **💾 Memória**: 150 imagens/raça (otimizado)
- **🔄 Estabilidade**: Transfer learning com backbone congelado

### **🚀 Como Executar o Cenário BALANCED**

```bash
cd src
python3 train_with_config.py --scenario balanced
```

### **📊 Configuração Automática**

```json
{
  "scenario": "balanced",
  "model_type": "auto",           // Seleciona DogBreedCNN automaticamente
  "batch_size": 32,               // Otimizado para CPU/GPU
  "img_size": 224,                // Resolução alta para melhor acurácia
  "epochs": 30,                   // Convergência otimizada
  "expected_accuracy": 88.0,      // Meta realista
  "min_images_per_class": 10,     // Usa transfer learning
  "max_images_per_class": 150     // Limita para otimização
}
```

### **🧠 Arquitetura Selecionada**

**Modelo**: `DogBreedCNN` (transfer learning)
**Backbone**: ResNet50V2 pré-treinado (congelado)
**Neurônios**: 887 nas camadas densas
**Parâmetros treináveis**: 1.2M (apenas camadas de classificação)

### **⏱️ Tempo Estimado**

- **Dataset atual**: 20,428 imagens
- **Passos por época**: 638
- **Tempo por época**: ~26.6 minutos
- **Tempo total**: ~13.3 horas
- **Com early stopping**: ~7-11 horas (típico)

### **🎯 Resultados Esperados**

- **Acurácia de treino**: 85-90%
- **Acurácia de validação**: 80-88%
- **Overfitting**: Mínimo (devido ao backbone congelado)
- **Generalização**: Excelente para novas imagens

### **💡 Dicas para Melhor Performance**

1. **Verifique a consistência**: Treino e validação devem ter o mesmo número de classes
2. **Monitore o treinamento**: Use `--show-config` para ver configurações
3. **Ajuste se necessário**: Use `--interactive` para modificações
4. **Salve configurações**: Confirme quando perguntado

### **🔧 Solução de Problemas Comuns**

**Erro de classes inconsistentes:**
```bash
# Verificar número de classes
ls data/train/ | wc -l    # Deve ser igual a:
ls data/validation/ | wc -l
```

**Erro de memória:**
```bash
# Reduzir batch size
python3 train_with_config.py --interactive
# Escolha batch_size menor (16 ou 8)
```

## ⚙️ Configurações Avançadas

### Data Augmentation
O sistema aplica automaticamente:
- Rotação: ±20°
- Translação: ±20%
- Zoom: ±20%
- Flip horizontal
- Shear: ±20%

### Otimizações
- **Batch Normalization**: Para treinamento mais estável
- **Dropout**: Para evitar overfitting
- **Learning Rate Scheduling**: Redução automática
- **Early Stopping**: Para evitar overfitting

## 🐛 Solução de Problemas

### Erro: "Segmentation fault"
Este é um problema conhecido com TensorFlow. Veja o [Guia de Solução de Problemas](TROUBLESHOOTING.md) para soluções detalhadas.

**Soluções rápidas**:
```bash
# Solução 1: Reinstalar TensorFlow
pip uninstall tensorflow tensorflow-gpu
pip install tensorflow==2.10.0

# Solução 2: Usar versão CPU-only
pip install tensorflow-cpu==2.10.0

# Solução 3: Usar demonstração simplificada
python simple_demo.py
```

### Erro: "CUDA out of memory"
- Reduza `BATCH_SIZE`
- Use `IMG_SIZE` menor
- Feche outros programas que usam GPU

### Erro: "Directory not found"
- Verifique se as pastas `data/train` e `data/validation` existem
- Confirme a estrutura de pastas

### Baixa Acurácia
- Aumente o número de imagens por classe
- Use data augmentation
- Tente fine-tuning
- Ajuste hiperparâmetros

## 📝 Logs e Resultados

Os resultados são salvos em:
- `models/cnn_dog_breed.h5`: Modelo treinado
- `logs/`: Visualizações e informações

### Interpretação dos Resultados
- **Acurácia > 90%**: Excelente
- **Acurácia 80-90%**: Bom
- **Acurácia 70-80%**: Aceitável
- **Acurácia < 70%**: Precisa de melhorias

## 📱 Futuras Etapas

- **Conversão para Dispositivos Móveis**: TensorFlow Lite ou ONNX
- **Detecção em Tempo Real**: Comparação com YOLOv5/YOLOv8
- **API REST**: Interface web para upload e sugestão automática
- **Recomendações Personalizadas**: Cuidados e comportamento por raça
- **Integração com Apps**: SDK para aplicações móveis

## 🤝 Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request


## 📜 Licença
Este projeto é licenciado sob os termos da **GNU Affero General Public License v3.0 (AGPL-3.0)**.  
Veja o arquivo [LICENSE](./LICENSE.txt) para mais detalhes.

## 👨‍💻 Autor

**Jonas Santos da Silva**  
CEO | CONTADOR | Desenv. de Software | Pesquisador em IA  
[linkedin.com/in/jonas-ceo](https://linkedin.com/in/jonas-ceo)

## 🙏 Agradecimentos

- TensorFlow/Keras pela framework
- Stanford Dogs Dataset pelos dados
- Comunidade de deep learning
- Contribuidores e testadores do projeto  