#!/usr/bin/env python3
"""
Script completo para treinamento otimizado:
- DogBreedCNN (transfer learning)
- Dataset balanceado (70/15/15)
- Apple M4 otimizado (MPS)
- Meta: >88% acurácia
"""

import os
import shutil
import random
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from model import DogBreedCNN, SimpleDogBreedCNN
from utils import plot_training_history, create_data_generators

def redistribute_dataset():
    """Redistribui dataset para 70% treino / 15% val / 15% teste"""
    
    print("🔄 REDISTRIBUINDO DATASET")
    print("=" * 50)
    
    data_dir = '../data'
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'validation')
    test_dir = os.path.join(data_dir, 'test')
    
    # Criar diretórios se não existirem
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Estatísticas antes
    total_images = 0
    class_stats = {}
    
    for breed in os.listdir(train_dir):
        if os.path.isdir(os.path.join(train_dir, breed)):
            breed_path = os.path.join(train_dir, breed)
            images = [f for f in os.listdir(breed_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            class_stats[breed] = len(images)
            total_images += len(images)
    
    print(f"   🏷️  Classes: {len(class_stats)}")
    print(f"   🖼️  Total de imagens: {total_images}")
    print(f"   📈 Média por classe: {total_images/len(class_stats):.1f}")
    
    # Redistribuir cada classe
    print(f"\n🔄 REDISTRIBUINDO CLASSES...")
    print("-" * 40)
    
    success_count = 0
    for breed in class_stats:
        breed_path = os.path.join(train_dir, breed)
        images = [f for f in os.listdir(breed_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if len(images) < 10:
            print(f"   ⚠️  {breed}: {len(images)} imagens (muito poucas, pulando)")
            continue
        
        # Calcular quantidades para cada split
        n_train = int(len(images) * 0.7)
        n_val = int(len(images) * 0.15)
        n_test = len(images) - n_train - n_val
        
        # Embaralhar imagens
        random.shuffle(images)
        
        # Dividir imagens
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        
        # Criar diretórios de destino
        val_breed_dir = os.path.join(val_dir, breed)
        test_breed_dir = os.path.join(test_dir, breed)
        os.makedirs(val_breed_dir, exist_ok=True)
        os.makedirs(test_breed_dir, exist_ok=True)
        
        # Mover imagens de validação
        for img in val_images:
            src = os.path.join(breed_path, img)
            dst = os.path.join(val_breed_dir, img)
            shutil.move(src, dst)
        
        # Mover imagens de teste
        for img in test_images:
            src = os.path.join(breed_path, img)
            dst = os.path.join(test_breed_dir, img)
            shutil.move(src, dst)
        
        print(f"   ✅ {breed}: {len(train_images)} treino, {len(val_images)} val, {len(test_images)} teste")
        success_count += 1
    
    # Estatísticas após redistribuição
    print(f"\n📊 ESTATÍSTICAS APÓS REDISTRIBUIÇÃO:")
    print("-" * 40)
    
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
    
    total_after = train_count + val_count + test_count
    
    print(f"   🏷️  Classes processadas: {success_count}")
    print(f"   🖼️  Treino: {train_count} ({train_count/total_after*100:.1f}%)")
    print(f"   🖼️  Validação: {val_count} ({val_count/total_after*100:.1f}%)")
    print(f"   🖼️  Teste: {test_count} ({test_count/total_after*100:.1f}%)")
    print(f"   🖼️  Total: {total_after}")
    
    return True

def setup_m4_optimization():
    """Configura otimizações para Apple M4"""
    
    print("🍎 CONFIGURANDO OTIMIZAÇÕES APPLE M4")
    print("=" * 50)
    
    # Verificar se MPS está disponível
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

def main():
    """Função principal de treinamento otimizado"""
    
    print("🚀 TREINAMENTO OTIMIZADO: DogBreedCNN + Dataset Balanceado + M4")
    print("=" * 70)
    print("🎯 Objetivo: >88% acurácia com transfer learning")
    print("🍎 Hardware: Apple M4 otimizado (MPS)")
    print("📊 Dataset: 70% treino / 15% val / 15% teste")
    print()
    
    # Configurações otimizadas
    IMG_SIZE = 224
    BATCH_SIZE = 32  # Batch otimizado para M4
    EPOCHS = 100     # Mais épocas para convergir
    LEARNING_RATE = 0.001  # LR mais baixo para estabilidade
    
    # Caminhos dos dados
    train_dir = '../data/train'
    validation_dir = '../data/validation'
    model_save_path = '../models/cnn_dog_breed_optimized_m4.keras'
    logs_dir = '../logs'
    
    # Confirmar redistribuição
    print("🔄 PRIMEIRO PASSO: Redistribuir dataset")
    confirm = input("Redistribuir dataset para 70/15/15? (s/n): ").strip().lower()
    
    if confirm == 's':
        if redistribute_dataset():
            print("✅ Dataset redistribuído com sucesso!")
        else:
            print("❌ Erro na redistribuição")
            return
    else:
        print("⚠️  Usando dataset atual (não balanceado)")
    
    # Configurar otimizações M4
    m4_available = setup_m4_optimization()
    
    # Verificar se diretórios existem
    if not os.path.exists(train_dir) or not os.path.exists(validation_dir):
        print("❌ Erro: Diretórios de dados não encontrados")
        return
    
    # Obter número de classes
    breed_classes = sorted([d for d in os.listdir(train_dir) 
                           if os.path.isdir(os.path.join(train_dir, d))])
    num_classes = len(breed_classes)
    
    if num_classes == 0:
        print("❌ Erro: Nenhuma raça encontrada no diretório de treino.")
        return
    
    print(f"✅ Número de raças encontradas: {num_classes}")
    
    # Criar geradores de dados
    print("🔄 Criando geradores de dados...")
    train_generator, validation_generator = create_data_generators(
        train_dir, validation_dir, IMG_SIZE, BATCH_SIZE
    )
    
    # SEMPRE usar DogBreedCNN para alta acurácia
    print("🧠 Criando DogBreedCNN (transfer learning)...")
    model = DogBreedCNN(num_classes=num_classes, img_size=IMG_SIZE, backbone='resnet50')
    
    # Compilar modelo
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("📊 Resumo do modelo:")
    model.summary()
    
    # Callbacks otimizados
    callbacks = [
        ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=20,  # Mais paciência para convergir
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,  # Mais paciência para LR
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Treinar modelo
    print("🚀 Iniciando treinamento otimizado...")
    print(f"   📊 Épocas: {EPOCHS}")
    print(f"   📦 Batch Size: {BATCH_SIZE}")
    print(f"   📈 Learning Rate: {LEARNING_RATE}")
    print(f"   🎯 Meta: >88% acurácia")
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
    with open(os.path.join(logs_dir, 'breed_classes_optimized_m4.txt'), 'w') as f:
        for i, breed in enumerate(breed_classes):
            f.write(f"{i}: {breed}\n")
    
    print(f"✅ Treinamento otimizado concluído!")
    print(f"📁 Modelo salvo em: {model_save_path}")
    print(f"📊 Logs salvos em: {logs_dir}")

if __name__ == "__main__":
    main()
