import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from model import DogBreedCNN, SimpleDogBreedCNN
from utils import plot_training_history, create_data_generators

def main(img_size=None, batch_size=None, epochs=None, learning_rate=None):
    # Configurações (podem ser sobrescritas por parâmetros ou variáveis globais)
    IMG_SIZE = img_size if img_size is not None else globals().get('IMG_SIZE', 224)
    BATCH_SIZE = batch_size if batch_size is not None else globals().get('BATCH_SIZE', 32)
    EPOCHS = epochs if epochs is not None else globals().get('EPOCHS', 50)
    LEARNING_RATE = learning_rate if learning_rate is not None else globals().get('LEARNING_RATE', 0.001)
    
    # Caminhos dos dados
    train_dir = '../data/train'
    validation_dir = '../data/validation'
    model_save_path = '../models/cnn_dog_breed.h5'
    logs_dir = '../logs'
    
    # Criar diretório de logs se não existir
    os.makedirs(logs_dir, exist_ok=True)
    
    # Verificar se os diretórios de dados existem
    if not os.path.exists(train_dir):
        print(f"Erro: Diretório de treino não encontrado: {train_dir}")
        print("Por favor, organize suas imagens nas pastas data/train/ e data/validation/")
        return
    
    if not os.path.exists(validation_dir):
        print(f"Erro: Diretório de validação não encontrado: {validation_dir}")
        print("Por favor, organize suas imagens nas pastas data/train/ e data/validation/")
        return
    
    # Obter número de classes (raças)
    breed_classes = sorted([d for d in os.listdir(train_dir) 
                           if os.path.isdir(os.path.join(train_dir, d))])
    num_classes = len(breed_classes)
    
    if num_classes == 0:
        print("Erro: Nenhuma raça encontrada no diretório de treino.")
        print("Por favor, organize suas imagens em pastas por raça.")
        return
    
    print(f"Número de raças encontradas: {num_classes}")
    print(f"Raças: {breed_classes}")
    
    # Verificar se há imagens suficientes
    total_train_images = 0
    for breed in breed_classes:
        breed_path = os.path.join(train_dir, breed)
        num_images = len([f for f in os.listdir(breed_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        total_train_images += num_images
        print(f"  {breed}: {num_images} imagens")
    
    print(f"Total de imagens de treino: {total_train_images}")
    
    if total_train_images < num_classes * 10:
        print("Aviso: Poucas imagens por classe. Considere usar a CNN simples.")
        use_simple_cnn = True
    else:
        use_simple_cnn = False
    
    try:
        # Criar geradores de dados
        print("Criando geradores de dados...")
        train_generator, validation_generator = create_data_generators(
            train_dir, validation_dir, IMG_SIZE, BATCH_SIZE
        )
        
        # Criar modelo
        print("Criando modelo...")
        if use_simple_cnn:
            print("Usando CNN simples (poucos dados)")
            model = SimpleDogBreedCNN(num_classes=num_classes, img_size=IMG_SIZE)
        else:
            print("Usando CNN com transfer learning")
            model = DogBreedCNN(num_classes=num_classes, img_size=IMG_SIZE)
        
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Resumo do modelo:")
        model.summary()
        
        # Callbacks
        callbacks = [
            ModelCheckpoint(
                model_save_path.replace('.h5', '.keras'),  # Usar formato .keras
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Treinar modelo
        print("Iniciando treinamento...")
        history = model.fit(
            train_generator,
            epochs=EPOCHS,
            validation_data=validation_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        # Salvar histórico de treinamento
        plot_training_history(history, logs_dir)
        
        # Avaliar modelo final
        print("\nAvaliando modelo final...")
        test_loss, test_accuracy = model.evaluate(validation_generator, verbose=1)
        print(f"Acurácia final no conjunto de validação: {test_accuracy:.4f}")
        
        # Salvar informações das classes
        with open(os.path.join(logs_dir, 'breed_classes.txt'), 'w') as f:
            for i, breed in enumerate(breed_classes):
                f.write(f"{i}: {breed}\n")
        
        print(f"Modelo salvo em: {model_save_path}")
        print(f"Logs salvos em: {logs_dir}")
        
    except Exception as e:
        print(f"Erro durante o treinamento: {e}")
        print("Verifique se todas as dependências estão instaladas corretamente.")
        return

if __name__ == "__main__":
    main()