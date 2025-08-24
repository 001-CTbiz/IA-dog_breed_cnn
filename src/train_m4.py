#!/usr/bin/env python3
"""
Script de treinamento otimizado para Apple M4 (MPS)
"""

import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from model import DogBreedCNN, SimpleDogBreedCNN
from utils import plot_training_history, create_data_generators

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
        
        # Configurar XLA (desabilitado para evitar conflitos com MPS)
        try:
            # tf.config.optimizer.set_jit(True)  # Desabilitado temporariamente
            print("   ⚠️  XLA desabilitado para compatibilidade MPS")
        except Exception as e:
            print(f"   ⚠️  XLA não disponível: {e}")
        
        return True
    else:
        print("❌ GPU não detectada - Usando CPU")
        return False

def main():
    """Função principal de treinamento M4"""
    
    # Configurações otimizadas para M4
    IMG_SIZE = 224
    BATCH_SIZE = 64  # Batch maior para M4
    EPOCHS = 50
    LEARNING_RATE = 0.01
    
    # Caminhos dos dados
    train_dir = '../data/train'
    validation_dir = '../data/validation'
    model_save_path = '../models/cnn_dog_breed_m4_optimized.keras'
    logs_dir = '../logs'
    
    # Configurar otimizações M4
    m4_available = setup_m4_optimization()
    
    # Verificar se diretórios existem
    if not os.path.exists(train_dir) or not os.path.exists(validation_dir):
        print("❌ Erro: Diretórios de dados não encontrados")
        print("Por favor, organize suas imagens nas pastas data/train/ e data/validation/")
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
    
    # Criar modelo
    print("🧠 Criando modelo...")
    if num_classes * 10 > 20000:  # Muitos dados
        print("🚀 Usando DogBreedCNN (transfer learning)")
        model = DogBreedCNN(num_classes=num_classes, img_size=IMG_SIZE)
    else:
        print("⚡ Usando SimpleDogBreedCNN (modelo leve)")
        model = SimpleDogBreedCNN(num_classes=num_classes, img_size=IMG_SIZE)
    
    # Compilar modelo
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("📊 Resumo do modelo:")
    model.summary()
    
    # Callbacks otimizados para M4
    callbacks = [
        ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=8,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Treinar modelo
    print("🚀 Iniciando treinamento otimizado para M4...")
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
    
    print(f"🎯 Acurácia final: {test_accuracy:.4f}")
    
    # Salvar informações das classes
    with open(os.path.join(logs_dir, 'breed_classes_m4.txt'), 'w') as f:
        for i, breed in enumerate(breed_classes):
            f.write(f"{i}: {breed}\n")
    
    print(f"✅ Treinamento M4 concluído!")
    print(f"📁 Modelo salvo em: {model_save_path}")
    print(f"📊 Logs salvos em: {logs_dir}")

if __name__ == "__main__":
    main()
