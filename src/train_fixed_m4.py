#!/usr/bin/env python3
"""
TREINAMENTO CORRIGIDO PARA 88% ACURÁCIA
- Dataset balanceado (70/15/15)
- DogBreedCNN com transfer learning
- Hiperparâmetros otimizados
- Apple M4 + MPS
"""

import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from model import DogBreedCNN
from utils import plot_training_history, create_data_generators

def setup_m4_optimization():
    """Configura otimizações para Apple M4"""
    
    print("🍎 CONFIGURANDO OTIMIZAÇÕES APPLE M4")
    print("=" * 50)
    
    if tf.config.list_physical_devices('GPU'):
        print("✅ GPU detectada - Configurando MPS...")
        
        # Configurar crescimento de memória
        for gpu in tf.config.experimental.list_physical_devices('GPU'):
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
                print(f"   📈 Crescimento de memória habilitado para GPU")
            except RuntimeError as e:
                print(f"   ⚠️  Erro ao configurar GPU: {e}")
        
        # Habilitar mixed precision
        try:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
            print("   🔧 Mixed precision (FP16) habilitado")
        except Exception as e:
            print(f"   ⚠️  Mixed precision não disponível: {e}")
        
        return True
    else:
        print("❌ GPU não detectada - Usando CPU")
        return False

def verify_dataset_balance():
    """Verifica se o dataset está balanceado"""
    
    print("🔍 VERIFICANDO BALANCEAMENTO DO DATASET")
    print("=" * 50)
    
    train_dir = '../data/train'
    val_dir = '../data/validation'
    test_dir = '../data/test'
    
    # Contar imagens
    train_count = sum(len([f for f in os.listdir(os.path.join(train_dir, d)) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                      for d in os.listdir(train_dir) 
                      if os.path.isdir(os.path.join(train_dir, d)))
    
    val_count = sum(len([f for f in os.listdir(os.path.join(val_dir, d)) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                    for d in os.listdir(val_dir) 
                    if os.path.isdir(os.path.join(val_dir, d)))
    
    test_count = sum(len([f for f in os.listdir(os.path.join(test_dir, d)) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                     for d in os.listdir(test_dir) 
                     if os.path.isdir(os.path.join(test_dir, d)))
    
    total = train_count + val_count + test_count
    
    print(f"   🖼️  Treino: {train_count} ({train_count/total*100:.1f}%)")
    print(f"   🖼️  Validação: {val_count} ({val_count/total*100:.1f}%)")
    print(f"   🖼️  Teste: {test_count} ({test_count/total*100:.1f}%)")
    print(f"   🖼️  Total: {total}")
    
    # Verificar se está balanceado
    train_ratio = train_count / total
    val_ratio = val_count / total
    test_ratio = test_count / total
    
    if (0.65 <= train_ratio <= 0.75 and 
        0.10 <= val_ratio <= 0.20 and 
        0.10 <= test_ratio <= 0.20):
        print("   ✅ Dataset balanceado corretamente!")
        return True
    else:
        print("   ❌ Dataset desbalanceado!")
        print("   ⚠️  Execute: python3 fix_dataset_urgent.py")
        return False

def main():
    """Função principal de treinamento corrigido"""
    
    print("🚀 TREINAMENTO CORRIGIDO: DogBreedCNN + Dataset Balanceado + M4")
    print("=" * 70)
    print("🎯 Objetivo: >88% acurácia com transfer learning")
    print("🍎 Hardware: Apple M4 otimizado (MPS)")
    print("📊 Dataset: 70% treino / 15% val / 15% teste")
    print()
    
    # Verificar dataset primeiro
    if not verify_dataset_balance():
        print("\n❌ ERRO: Dataset não está balanceado!")
        print("Execute primeiro: python3 fix_dataset_urgent.py")
        return
    
    # Configurações CORRIGIDAS para 88%
    IMG_SIZE = 224
    BATCH_SIZE = 16      # Batch menor para estabilidade
    EPOCHS = 200         # Muitas mais épocas para convergir
    LEARNING_RATE = 0.0001  # LR muito mais baixo para estabilidade
    
    # Caminhos dos dados
    train_dir = '../data/train'
    validation_dir = '../data/validation'
    model_save_path = '../models/cnn_dog_breed_fixed_m4.keras'
    logs_dir = '../logs'
    
    # Configurar otimizações M4
    m4_available = setup_m4_optimization()
    
    # Obter número de classes
    breed_classes = sorted([d for d in os.listdir(train_dir) 
                           if os.path.isdir(os.path.join(train_dir, d))])
    num_classes = len(breed_classes)
    
    if num_classes == 0:
        print("❌ Erro: Nenhuma raça encontrada no diretório de treino.")
        return
    
    print(f"✅ Número de raças encontradas: {num_classes}")
    
    # Criar geradores de dados com data augmentation
    print("🔄 Criando geradores de dados com augmentation...")
    
    # Data augmentation mais agressivo
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    validation_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    # SEMPRE usar DogBreedCNN para alta acurácia
    print("🧠 Criando DogBreedCNN (transfer learning)...")
    model = DogBreedCNN(num_classes=num_classes, img_size=IMG_SIZE, backbone='resnet50')
    
    # Compilar modelo com otimizador otimizado
    optimizer = Adam(
        learning_rate=LEARNING_RATE,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7
    )
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("📊 Resumo do modelo:")
    model.summary()
    
    # Callbacks otimizados para 88%
    callbacks = [
        ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=30,  # Muito mais paciência para convergir
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,    # Redução mais agressiva
            patience=15,   # Mais paciência para LR
            min_lr=1e-8,  # LR mínimo mais baixo
            verbose=1
        )
    ]
    
    # Treinar modelo
    print("🚀 Iniciando treinamento CORRIGIDO...")
    print(f"   📊 Épocas: {EPOCHS}")
    print(f"   📦 Batch Size: {BATCH_SIZE}")
    print(f"   📈 Learning Rate: {LEARNING_RATE}")
    print(f"   🎯 Meta: >88% acurácia")
    print(f"   🧠 Arquitetura: DogBreedCNN (transfer learning)")
    print(f"   📊 Dataset: Balanceado 70/15/15")
    print()
    
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Salvar histórico
    plot_training_history(history, logs_dir)
    
    # Avaliar modelo final
    print("📊 Avaliando modelo final...")
    test_loss, test_accuracy = model.evaluate(
        validation_generator, verbose=1
    )
    
    print(f"🎯 Acurácia final: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Verificar se atingiu a meta
    if test_accuracy >= 0.88:
        print("🎉 META ATINGIDA! Acurácia >= 88%")
    else:
        print(f"⚠️  Meta não atingida. Acurácia atual: {test_accuracy*100:.2f}%")
    
    # Salvar informações das classes
    with open(os.path.join(logs_dir, 'breed_classes_fixed_m4.txt'), 'w') as f:
        for i, breed in enumerate(breed_classes):
            f.write(f"{i}: {breed}\n")
    
    print(f"✅ Treinamento corrigido concluído!")
    print(f"📁 Modelo salvo em: {model_save_path}")
    print(f"📊 Logs salvos em: {logs_dir}")

if __name__ == "__main__":
    main()
