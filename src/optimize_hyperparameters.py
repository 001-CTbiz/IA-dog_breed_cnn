#!/usr/bin/env python3
"""
Script para otimizar hiperparâmetros baseado no sucesso do YOLO
"""

import json
import os

def optimize_config_for_yolo_performance():
    """
    Otimiza a configuração para alcançar performance similar ao YOLO
    """
    
    print("🚀 OTIMIZAÇÃO DE HIPERPARÂMETROS PARA YOLO")
    print("=" * 60)
    
    config_file = '../config.json'
    
    if not os.path.exists(config_file):
        print(f"❌ Arquivo de configuração não encontrado: {config_file}")
        return
    
    # Carregar configuração atual
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    print("📊 CONFIGURAÇÃO ATUAL:")
    print("-" * 40)
    print(f"   🎯 Cenário BALANCED:")
    print(f"      📦 Batch Size: {config['scenarios']['balanced'].get('batch_size', 'N/A')}")
    print(f"      🖼️  Img Size: {config['scenarios']['balanced'].get('img_size', 'N/A')}")
    print(f"      🔄 Épocas: {config['scenarios']['balanced'].get('epochs', 'N/A')}")
    print(f"      📈 Learning Rate: {config['scenarios']['balanced'].get('learning_rate', 'N/A')}")
    print(f"      🛡️  Early Stopping: {config['scenarios']['balanced'].get('early_stopping_patience', 'N/A')}")
    print(f"      🔄 Reduce LR: {config['scenarios']['balanced'].get('reduce_lr_patience', 'N/A')}")
    
    # Otimizações baseadas no YOLO
    print(f"\n🔧 OTIMIZAÇÕES RECOMENDADAS (baseadas no YOLO):")
    print("-" * 50)
    
    optimizations = {
        'batch_size': 32,           # YOLO usa 32
        'learning_rate': 0.01,      # YOLO usa 0.01
        'epochs': 30,               # Manter 30
        'img_size': 224,            # Manter 224
        'early_stopping_patience': 10,  # YOLO usa 10
        'reduce_lr_patience': 5,    # Reduzir de 3 para 5
        'min_delta': 0.001,         # Adicionar para early stopping
        'use_data_augmentation': True,
        'dropout_rate': 0.3,        # Reduzir de 0.5 para 0.3
        'batch_normalization': True,
        'optimizer': 'adam',
        'loss': 'categorical_crossentropy',
        'metrics': ['accuracy', 'top_5_accuracy']
    }
    
    print("   📦 Batch Size: 16 → 32 (maior estabilidade)")
    print("   📈 Learning Rate: 0.001 → 0.01 (convergência mais rápida)")
    print("   🛡️  Early Stopping: Patience 10 (evitar overfitting)")
    print("   🔄 Reduce LR: Patience 5 (ajuste mais suave)")
    print("   🎯 Dropout: 0.5 → 0.3 (menos agressivo)")
    print("   📊 Métricas: Adicionar top-5 accuracy")
    
    # Aplicar otimizações
    print(f"\n🔄 APLICANDO OTIMIZAÇÕES...")
    print("-" * 40)
    
    # Atualizar cenário BALANCED
    config['scenarios']['balanced'].update({
        'batch_size': optimizations['batch_size'],
        'learning_rate': optimizations['learning_rate'],
        'early_stopping_patience': optimizations['early_stopping_patience'],
        'reduce_lr_patience': optimizations['reduce_lr_patience'],
        'min_delta': optimizations['min_delta'],
        'dropout_rate': optimizations['dropout_rate'],
        'batch_normalization': optimizations['batch_normalization'],
        'optimizer': optimizations['optimizer'],
        'loss': optimizations['loss'],
        'metrics': optimizations['metrics'],
        'model_save_path': '../models/cnn_dog_breed_balanced_optimized.keras',
        'logs_dir': '../logs'
    })
    
    # Adicionar novo cenário YOLO_OPTIMIZED
    config['scenarios']['yolo_optimized'] = {
        'model_type': 'auto',
        'batch_size': 32,
        'img_size': 224,
        'epochs': 30,  # Mais épocas para YOLO
        'learning_rate': 0.01,
        'expected_accuracy': 95.0,  # Meta alta baseada no YOLO
        'min_images_per_class': 10,
        'max_images_per_class': 200,
        'use_data_augmentation': True,
        'early_stopping_patience': 10,
        'reduce_lr_patience': 5,
        'min_delta': 0.001,
        'dropout_rate': 0.3,
        'batch_normalization': True,
        'optimizer': 'adam',
        'loss': 'categorical_crossentropy',
        'metrics': ['accuracy', 'top_5_accuracy'],
        'model_save_path': '../models/cnn_dog_breed_yolo_optimized.keras',
        'logs_dir': '../logs',
        'description': 'Configuração otimizada baseada no YOLO - alta acurácia'
    }
    
    # Salvar configuração atualizada
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print("   ✅ Configuração atualizada!")
    print("   🆕 Novo cenário 'yolo_optimized' criado!")
    
    # Mostrar configuração otimizada
    print(f"\n📊 CONFIGURAÇÃO OTIMIZADA (BALANCED):")
    print("-" * 40)
    print(f"   📦 Batch Size: {config['scenarios']['balanced']['batch_size']}")
    print(f"   🖼️  Img Size: {config['scenarios']['balanced']['img_size']}")
    print(f"   🔄 Épocas: {config['scenarios']['balanced']['epochs']}")
    print(f"   📈 Learning Rate: {config['scenarios']['balanced']['learning_rate']}")
    print(f"   🛡️  Early Stopping: {config['scenarios']['balanced']['early_stopping_patience']}")
    print(f"   🔄 Reduce LR: {config['scenarios']['balanced']['reduce_lr_patience']}")
    print(f"   🎯 Dropout: {config['scenarios']['balanced']['dropout_rate']}")
    
    print(f"\n📊 NOVO CENÁRIO (YOLO_OPTIMIZED):")
    print("-" * 40)
    print(f"   📦 Batch Size: {config['scenarios']['yolo_optimized']['batch_size']}")
    print(f"   🖼️  Img Size: {config['scenarios']['yolo_optimized']['img_size']}")
    print(f"   🔄 Épocas: {config['scenarios']['yolo_optimized']['epochs']}")
    print(f"   📈 Learning Rate: {config['scenarios']['yolo_optimized']['learning_rate']}")
    print(f"   🎯 Acurácia Esperada: {config['scenarios']['yolo_optimized']['expected_accuracy']}%")
    
    # Recomendações finais
    print(f"\n🎯 RECOMENDAÇÕES PARA TREINAMENTO:")
    print("-" * 40)
    print("   1️⃣  Execute: python3 fix_dataset_distribution.py")
    print("   2️⃣  Treine com: python3 train_with_config.py --scenario yolo_optimized")
    print("   3️⃣  Monitore: logs/training_history.png")
    print("   4️⃣  Meta: Acurácia > 90% (similar ao YOLO)")
    
    return True

def main():
    """Função principal"""
    
    print("🎯 OTIMIZAÇÃO PARA ALCANÇAR PERFORMANCE DO YOLO")
    print("=" * 70)
    print("📊 Objetivo: Ajustar hiperparâmetros para acurácia similar ao YOLO")
    print("🔧 Base: Análise da configuração YOLO bem-sucedida")
    print()
    
    # Confirmar ação
    confirm = input("🔄 Esta operação irá atualizar o config.json.\n"
                   "Continuar? (s/n): ").strip().lower()
    
    if confirm != 's':
        print("❌ Operação cancelada.")
        return
    
    # Executar otimização
    if optimize_config_for_yolo_performance():
        print(f"\n🎉 OTIMIZAÇÃO CONCLUÍDA!")
        print(f"   📁 Configuração salva em: ../config.json")
        print(f"   🆕 Novo cenário 'yolo_optimized' disponível")
        print(f"   🚀 Agora você pode treinar com parâmetros otimizados!")
    else:
        print("❌ Erro durante a otimização.")

if __name__ == "__main__":
    main()
