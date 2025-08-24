#!/usr/bin/env python3
"""
Script de treinamento com backbone descongelado para melhor acurácia
Corrige o problema de transfer learning congelado
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from model import DogBreedCNN, SimpleDogBreedCNN
from utils import plot_training_history, create_data_generators

def main():
    # Configurações otimizadas
    IMG_SIZE = 224
    BATCH_SIZE = 16  # Reduzido para M4
    EPOCHS = 30
    LEARNING_RATE = 0.0001  # Menor para fine-tuning
    
    # Caminhos dos dados
    train_dir = '../data/train'
    validation_dir = '../data/validation'
    model_save_path = '../models/cnn_dog_breed_unfreeze.keras'  # Formato .keras
    logs_dir = '../logs'
    
    # Criar diretório de logs se não existir
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs('../models', exist_ok=True)
    
    # Verificar se os diretórios de dados existem
    if not os.path.exists(train_dir):
        print(f"Erro: Diretório de treino não encontrado: {train_dir}")
        return
    
    if not os.path.exists(validation_dir):
        print(f"Erro: Diretório de validação não encontrado: {validation_dir}")
        return
    
    # Obter número de classes (raças)
    breed_classes = sorted([d for d in os.listdir(train_dir) 
                           if os.path.isdir(os.path.join(train_dir, d))])
    num_classes = len(breed_classes)
    
    print(f"🎯 TREINAMENTO COM BACKBONE DESCONGELADO")
    print("=" * 50)
    print(f"Número de raças: {num_classes}")
    print(f"Formato do modelo: .keras (recomendado)")
    print(f"Learning rate: {LEARNING_RATE} (otimizado para fine-tuning)")
    
    try:
        # Criar geradores de dados com limite
        print("\n📊 Criando geradores de dados...")
        train_generator, validation_generator = create_data_generators(
            train_dir, validation_dir, IMG_SIZE, BATCH_SIZE, 
            augmentation=True, max_images_per_class=100  # Limitar para acelerar
        )
        
        # Criar modelo
        print("\n🧠 Criando modelo...")
        model = DogBreedCNN(num_classes=num_classes, img_size=IMG_SIZE)
        
        # PRIMEIRA FASE: Treinar só camadas densas (5 épocas)
        print("\n🔥 FASE 1: Treinando apenas camadas densas...")
        model.compile(
            optimizer=Adam(learning_rate=0.001),  # LR mais alto para densas
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks para fase 1
        callbacks_phase1 = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        ]
        
        # Treinar fase 1
        history_phase1 = model.fit(
            train_generator,
            epochs=5,
            validation_data=validation_generator,
            callbacks=callbacks_phase1,
            verbose=1
        )
        
        # SEGUNDA FASE: Descongelar backbone parcialmente
        print("\n🔥 FASE 2: Descongelando backbone parcialmente...")
        model.unfreeze_backbone(num_layers=20)  # Últimas 20 camadas
        
        # Recompilar com LR menor
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Resumo do modelo após descongelar:")
        model.summary()
        
        # Callbacks para fase 2
        callbacks_phase2 = [
            ModelCheckpoint(
                model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=8,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-8,
                verbose=1
            )
        ]
        
        # Treinar fase 2
        print("\n🚀 Iniciando fine-tuning...")
        history_phase2 = model.fit(
            train_generator,
            epochs=EPOCHS-5,  # Restante das épocas
            validation_data=validation_generator,
            callbacks=callbacks_phase2,
            verbose=1
        )
        
        # Combinar históricos
        combined_history = {
            'accuracy': history_phase1.history['accuracy'] + history_phase2.history['accuracy'],
            'val_accuracy': history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy'],
            'loss': history_phase1.history['loss'] + history_phase2.history['loss'],
            'val_loss': history_phase1.history['val_loss'] + history_phase2.history['val_loss']
        }
        
        # Salvar histórico
        class CombinedHistory:
            def __init__(self, history_dict):
                self.history = history_dict
        
        combined_hist_obj = CombinedHistory(combined_history)
        plot_training_history(combined_hist_obj, logs_dir)
        
        # Avaliar modelo final
        print("\n📈 Avaliando modelo final...")
        test_loss, test_accuracy = model.evaluate(validation_generator, verbose=1)
        
        print(f"\n🎯 RESULTADOS FINAIS:")
        print("=" * 30)
        print(f"✅ Acurácia final: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        print(f"✅ Modelo salvo: {model_save_path}")
        print(f"✅ Formato: .keras (recomendado)")
        
        # Salvar informações das classes
        with open(os.path.join(logs_dir, 'breed_classes_unfreeze.txt'), 'w') as f:
            for i, breed in enumerate(breed_classes):
                f.write(f"{i}: {breed}\n")
        
        # Comparação esperada
        print(f"\n📊 COMPARAÇÃO:")
        print(f"   Modelo anterior (congelado): ~5-6%")
        print(f"   Modelo atual (descongelado): {test_accuracy*100:.2f}%")
        print(f"   Melhoria esperada: {((test_accuracy*100) - 6):.2f} pontos percentuais")
        
    except Exception as e:
        print(f"❌ Erro durante o treinamento: {e}")
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    main() 