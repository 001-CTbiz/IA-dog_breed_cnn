#!/usr/bin/env python3
"""
Gerenciador de Configuração para Treinamento
Permite configurar cenários de treinamento via arquivo JSON ou interface interativa
"""

import json
import os
import sys
from typing import Dict, Any, Optional

class ConfigManager:
    """Gerenciador de configurações de treinamento"""
    
    def __init__(self, config_file: str = "../config.json"):
        self.config_file = config_file
        self.config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Carrega configuração do arquivo JSON"""
        try:
            with open(self.config_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Arquivo de configuração não encontrado: {self.config_file}")
            return self.get_default_config()
        except json.JSONDecodeError:
            print(f"Erro ao ler arquivo de configuração: {self.config_file}")
            return self.get_default_config()
    
    def save_config(self) -> None:
        """Salva configuração no arquivo JSON"""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"✅ Configuração salva em: {self.config_file}")
        except Exception as e:
            print(f"❌ Erro ao salvar configuração: {e}")
    
    def get_default_config(self) -> Dict[str, Any]:
        """Retorna configuração padrão"""
        return {
            "training_config": {
                "model_type": "auto",
                "batch_size": 32,
                "img_size": 224,
                "epochs": 50,
                "learning_rate": 0.001,
                "expected_accuracy": 88.0,
                "min_images_per_class": 10,
                "max_images_per_class": 200,
                "use_data_augmentation": True,
                "early_stopping_patience": 10,
                "reduce_lr_patience": 5,
                "model_save_path": "../models/cnn_dog_breed.h5",
                "logs_dir": "../logs"
            },
            "scenarios": {
                "fast_test": {
                    "description": "Teste rápido para desenvolvimento",
                    "model_type": "SimpleDogBreedCNN",
                    "batch_size": 16,
                    "img_size": 128,
                    "epochs": 20,
                    "expected_accuracy": 75.0,
                    "min_images_per_class": 5,
                    "max_images_per_class": 50
                },
                "balanced": {
                    "description": "Equilíbrio entre velocidade e acurácia",
                    "model_type": "auto",
                    "batch_size": 32,
                    "img_size": 224,
                    "epochs": 30,
                    "expected_accuracy": 88.0,
                    "min_images_per_class": 10,
                    "max_images_per_class": 150
                },
                "high_accuracy": {
                    "description": "Máxima acurácia (mais tempo)",
                    "model_type": "DogBreedCNN",
                    "batch_size": 32,
                    "img_size": 224,
                    "epochs": 50,
                    "expected_accuracy": 92.0,
                    "min_images_per_class": 15,
                    "max_images_per_class": 200
                }
            },
            "data_paths": {
                "train_dir": "../data/train",
                "validation_dir": "../data/validation"
            },
            "hardware": {
                "use_gpu": False,
                "memory_limit": "auto",
                "num_workers": 4
            }
        }
    
    def get_training_config(self, scenario: Optional[str] = None) -> Dict[str, Any]:
        """Retorna configuração de treinamento"""
        if scenario and scenario in self.config["scenarios"]:
            # Mescla configuração base com cenário específico
            base_config = self.config["training_config"].copy()
            scenario_config = self.config["scenarios"][scenario]
            base_config.update(scenario_config)
            return base_config
        return self.config["training_config"]
    
    def list_scenarios(self) -> None:
        """Lista todos os cenários disponíveis"""
        print("\n🎯 CENÁRIOS DISPONÍVEIS:")
        print("=" * 50)
        
        for name, scenario in self.config["scenarios"].items():
            print(f"\n📋 {name.upper()}")
            print(f"   Descrição: {scenario['description']}")
            print(f"   Modelo: {scenario['model_type']}")
            print(f"   Batch Size: {scenario['batch_size']}")
            print(f"   Tamanho Imagem: {scenario['img_size']}x{scenario['img_size']}")
            print(f"   Épocas: {scenario['epochs']}")
            print(f"   Acurácia Esperada: {scenario['expected_accuracy']}%")
            print(f"   Mín. Imagens/Classe: {scenario['min_images_per_class']}")
            print(f"   Máx. Imagens/Classe: {scenario.get('max_images_per_class', 'ilimitado')}")
    
    def interactive_config(self) -> Dict[str, Any]:
        """Interface interativa para configuração"""
        print("\n🎛️  CONFIGURADOR INTERATIVO")
        print("=" * 40)
        
        # Mostrar cenários disponíveis
        self.list_scenarios()
        
        # Escolher cenário ou configuração customizada
        print(f"\n📝 OPÇÕES:")
        print("1. Usar cenário pré-definido")
        print("2. Configuração customizada")
        print("3. Configuração atual")
        
        choice = input("\nEscolha uma opção (1-3): ").strip()
        
        if choice == "1":
            return self.select_scenario()
        elif choice == "2":
            return self.custom_config()
        else:
            return self.get_training_config()
    
    def select_scenario(self) -> Dict[str, Any]:
        """Seleciona um cenário pré-definido"""
        scenarios = list(self.config["scenarios"].keys())
        
        print(f"\n📋 CENÁRIOS DISPONÍVEIS:")
        for i, scenario in enumerate(scenarios, 1):
            desc = self.config["scenarios"][scenario]["description"]
            print(f"{i}. {scenario} - {desc}")
        
        try:
            choice = int(input(f"\nEscolha um cenário (1-{len(scenarios)}): "))
            if 1 <= choice <= len(scenarios):
                selected_scenario = scenarios[choice - 1]
                config = self.get_training_config(selected_scenario)
                print(f"\n✅ Cenário selecionado: {selected_scenario}")
                return config
            else:
                print("❌ Opção inválida. Usando configuração padrão.")
                return self.get_training_config()
        except ValueError:
            print("❌ Entrada inválida. Usando configuração padrão.")
            return self.get_training_config()
    
    def custom_config(self) -> Dict[str, Any]:
        """Configuração customizada interativa"""
        print("\n🔧 CONFIGURAÇÃO CUSTOMIZADA")
        print("=" * 30)
        
        config = self.get_training_config().copy()
        
        # Modelo
        print(f"\n🤖 TIPO DE MODELO:")
        print("1. auto (escolha automática)")
        print("2. DogBreedCNN (transfer learning)")
        print("3. SimpleDogBreedCNN (CNN simples)")
        
        model_choice = input("Escolha (1-3) [atual: auto]: ").strip()
        if model_choice == "2":
            config["model_type"] = "DogBreedCNN"
        elif model_choice == "3":
            config["model_type"] = "SimpleDogBreedCNN"
        
        # Batch Size
        batch_size = input(f"Batch Size [atual: {config['batch_size']}]: ").strip()
        if batch_size:
            try:
                config["batch_size"] = int(batch_size)
            except ValueError:
                print("❌ Valor inválido. Mantendo atual.")
        
        # Tamanho da imagem
        img_size = input(f"Tamanho da imagem [atual: {config['img_size']}]: ").strip()
        if img_size:
            try:
                config["img_size"] = int(img_size)
            except ValueError:
                print("❌ Valor inválido. Mantendo atual.")
        
        # Épocas
        epochs = input(f"Número de épocas [atual: {config['epochs']}]: ").strip()
        if epochs:
            try:
                config["epochs"] = int(epochs)
            except ValueError:
                print("❌ Valor inválido. Mantendo atual.")
        
        # Acurácia esperada
        accuracy = input(f"Acurácia esperada (%) [atual: {config['expected_accuracy']}]: ").strip()
        if accuracy:
            try:
                config["expected_accuracy"] = float(accuracy)
            except ValueError:
                print("❌ Valor inválido. Mantendo atual.")
        
        # Máximo de imagens por classe
        max_images = input(f"Máximo de imagens por classe [atual: {config.get('max_images_per_class', 'ilimitado')}]: ").strip()
        if max_images:
            try:
                config["max_images_per_class"] = int(max_images)
            except ValueError:
                print("❌ Valor inválido. Mantendo atual.")
        
        print(f"\n✅ Configuração customizada criada!")
        return config
    
    def show_config(self, config: Dict[str, Any]) -> None:
        """Mostra configuração atual"""
        print("\n📊 CONFIGURAÇÃO ATUAL:")
        print("=" * 30)
        print(f"🤖 Modelo: {config['model_type']}")
        print(f"📦 Batch Size: {config['batch_size']}")
        print(f"🖼️  Tamanho Imagem: {config['img_size']}x{config['img_size']}")
        print(f"🔄 Épocas: {config['epochs']}")
        print(f"📈 Acurácia Esperada: {config['expected_accuracy']}%")
        print(f"🖼️  Mín. Imagens/Classe: {config['min_images_per_class']}")
        print(f"🖼️  Máx. Imagens/Classe: {config.get('max_images_per_class', 'ilimitado')}")
        print(f"🎯 Learning Rate: {config['learning_rate']}")
        print(f"🛡️  Data Augmentation: {config['use_data_augmentation']}")
    
    def estimate_training_time(self, config: Dict[str, Any]) -> None:
        """Estima tempo de treinamento"""
        # Contar imagens
        train_dir = self.config["data_paths"]["train_dir"]
        try:
            import os
            total_images = sum(len([f for f in os.listdir(os.path.join(train_dir, breed)) 
                                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                             for breed in os.listdir(train_dir)
                             if os.path.isdir(os.path.join(train_dir, breed)))
            
            steps_per_epoch = total_images // config["batch_size"]
            
            # Estimativa de tempo (aproximada)
            if config["model_type"] == "SimpleDogBreedCNN":
                time_per_step = 1.0  # segundos
            else:
                time_per_step = 2.5  # segundos
            
            time_per_epoch = steps_per_epoch * time_per_step / 60  # minutos
            total_time = time_per_epoch * config["epochs"] / 60  # horas
            
            print(f"\n⏱️  ESTIMATIVA DE TEMPO:")
            print(f"   Total de imagens: {total_images}")
            print(f"   Passos por época: {steps_per_epoch}")
            print(f"   Tempo por época: ~{time_per_epoch:.1f} minutos")
            print(f"   Tempo total: ~{total_time:.1f} horas")
            
        except Exception as e:
            print(f"❌ Erro ao calcular estimativa: {e}")

def main():
    """Função principal para teste"""
    config_manager = ConfigManager()
    
    print("🎛️  GERENCIADOR DE CONFIGURAÇÃO")
    print("=" * 40)
    
    # Mostrar configuração atual
    current_config = config_manager.get_training_config()
    config_manager.show_config(current_config)
    
    # Mostrar cenários
    config_manager.list_scenarios()
    
    # Interface interativa
    new_config = config_manager.interactive_config()
    
    # Mostrar nova configuração
    config_manager.show_config(new_config)
    
    # Estimar tempo
    config_manager.estimate_training_time(new_config)
    
    # Salvar configuração
    save = input("\n💾 Salvar configuração? (s/n): ").strip().lower()
    if save == 's':
        config_manager.config["training_config"] = new_config
        config_manager.save_config()

if __name__ == "__main__":
    main() 