#!/usr/bin/env python3
"""
Script de treinamento com sistema de configuração
Usa config.json e config_manager.py para controlar parâmetros
"""

import os
import sys
import argparse
from config_manager import ConfigManager
from train import main as train_main

def main():
    """Função principal com configuração"""
    parser = argparse.ArgumentParser(description='Treinamento com configuração')
    parser.add_argument('--scenario', type=str, help='Cenário pré-definido (fast_test, balanced, high_accuracy)')
    parser.add_argument('--interactive', action='store_true', help='Modo interativo')
    parser.add_argument('--config-file', type=str, default='../config.json', help='Arquivo de configuração')
    parser.add_argument('--show-config', action='store_true', help='Mostrar configuração atual')
    parser.add_argument('--estimate-time', action='store_true', help='Estimar tempo de treinamento')
    
    args = parser.parse_args()
    
    # Inicializar gerenciador de configuração
    config_manager = ConfigManager(args.config_file)
    
    print("🎛️  TREINAMENTO COM CONFIGURAÇÃO")
    print("=" * 50)
    
    # Mostrar configuração atual
    if args.show_config:
        current_config = config_manager.get_training_config()
        config_manager.show_config(current_config)
        config_manager.estimate_training_time(current_config)
        return
    
    # Estimar tempo
    if args.estimate_time:
        current_config = config_manager.get_training_config()
        config_manager.estimate_training_time(current_config)
        return
    
    # Obter configuração
    if args.interactive:
        # Modo interativo
        config = config_manager.interactive_config()
    elif args.scenario:
        # Usar cenário específico
        if args.scenario in config_manager.config["scenarios"]:
            config = config_manager.get_training_config(args.scenario)
            print(f"✅ Usando cenário: {args.scenario}")
        else:
            print(f"❌ Cenário '{args.scenario}' não encontrado.")
            print("Cenários disponíveis:", list(config_manager.config["scenarios"].keys()))
            return
    else:
        # Usar configuração padrão
        config = config_manager.get_training_config()
        print("✅ Usando configuração padrão")
    
    # Mostrar configuração selecionada
    config_manager.show_config(config)
    config_manager.estimate_training_time(config)
    
    # Confirmar início do treinamento
    if args.interactive or args.scenario:
        confirm = input("\n🚀 Iniciar treinamento? (s/n): ").strip().lower()
        if confirm != 's':
            print("❌ Treinamento cancelado.")
            return
    
    # Salvar configuração se foi modificada
    if args.interactive:
        save = input("💾 Salvar configuração? (s/n): ").strip().lower()
        if save == 's':
            config_manager.config["training_config"] = config
            config_manager.save_config()
    
    # Iniciar treinamento com configuração
    print("\n🚀 INICIANDO TREINAMENTO...")
    print("=" * 30)
    
    # Modificar variáveis de ambiente para o treinamento
    os.environ['TRAINING_CONFIG'] = str(config)
    
    # Chamar função de treinamento original com configuração
    try:
        # Importar e executar treinamento com configuração
        from train import main as original_train
        import importlib
        import train
        
        # Modificar configurações no módulo train
        train.IMG_SIZE = config['img_size']
        train.BATCH_SIZE = config['batch_size']
        train.EPOCHS = config['epochs']
        train.LEARNING_RATE = config['learning_rate']
        
        # Executar treinamento com parâmetros
        original_train(
            img_size=config['img_size'],
            batch_size=config['batch_size'],
            epochs=config['epochs'],
            learning_rate=config['learning_rate']
        )
        
    except Exception as e:
        print(f"❌ Erro durante treinamento: {e}")
        print("Verifique se todas as dependências estão instaladas corretamente.")

def show_available_scenarios():
    """Mostra cenários disponíveis"""
    config_manager = ConfigManager()
    config_manager.list_scenarios()

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Modo interativo por padrão
        main()
    else:
        main() 