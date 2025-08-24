#!/usr/bin/env python3
"""
Demonstração simplificada do classificador de raças de cães
Esta versão não usa TensorFlow para evitar problemas de compatibilidade
"""

import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import random

class SimpleDogClassifier:
    """Classificador simples baseado em características básicas de imagem"""
    
    def __init__(self):
        self.breeds = []
        self.breed_features = {}
    
    def analyze_image(self, image_path):
        """Analisa características básicas de uma imagem"""
        try:
            img = Image.open(image_path)
            img_array = np.array(img)
            
            # Características básicas
            features = {
                'width': img_array.shape[1],
                'height': img_array.shape[0],
                'channels': img_array.shape[2] if len(img_array.shape) > 2 else 1,
                'mean_color': np.mean(img_array),
                'std_color': np.std(img_array),
                'brightness': np.mean(img_array) if len(img_array.shape) == 3 else img_array.mean()
            }
            
            return features
        except Exception as e:
            print(f"Erro ao analisar imagem {image_path}: {e}")
            return None
    
    def load_dataset_info(self, data_dir):
        """Carrega informações básicas do dataset"""
        if not os.path.exists(data_dir):
            print(f"Diretório não encontrado: {data_dir}")
            return
        
        self.breeds = []
        self.breed_features = {}
        
        for breed in os.listdir(data_dir):
            breed_path = os.path.join(data_dir, breed)
            if os.path.isdir(breed_path):
                self.breeds.append(breed)
                
                # Analisar algumas imagens da raça
                images = [f for f in os.listdir(breed_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                
                if images:
                    # Analisar primeira imagem como exemplo
                    sample_image = os.path.join(breed_path, images[0])
                    features = self.analyze_image(sample_image)
                    if features:
                        self.breed_features[breed] = features
        
        print(f"Dataset carregado: {len(self.breeds)} raças encontradas")
        for breed in self.breeds:
            print(f"  - {breed}")
    
    def predict_breed(self, image_path, top_k=3):
        """Faz predição baseada em características simples"""
        if not self.breed_features:
            print("Dataset não carregado. Use load_dataset_info() primeiro.")
            return []
        
        # Analisar imagem de entrada
        features = self.analyze_image(image_path)
        if not features:
            return []
        
        # Calcular similaridade simples
        similarities = []
        for breed, breed_feat in self.breed_features.items():
            # Similaridade baseada em características básicas
            color_sim = 1 - abs(features['mean_color'] - breed_feat['mean_color']) / 255
            brightness_sim = 1 - abs(features['brightness'] - breed_feat['brightness']) / 255
            
            # Média das similaridades
            similarity = (color_sim + brightness_sim) / 2
            similarities.append((breed, similarity))
        
        # Ordenar por similaridade
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def demo_prediction(self, image_path):
        """Demonstra predição com visualização"""
        if not os.path.exists(image_path):
            print(f"Imagem não encontrada: {image_path}")
            return
        
        # Fazer predição
        predictions = self.predict_breed(image_path, top_k=5)
        
        if not predictions:
            print("Não foi possível fazer predição.")
            return
        
        # Mostrar resultados
        print(f"\nAnálise da imagem: {image_path}")
        print("=" * 50)
        
        for i, (breed, confidence) in enumerate(predictions, 1):
            print(f"{i}. {breed}: {confidence:.3f} ({confidence*100:.1f}%)")
        
        # Visualização simples
        try:
            img = Image.open(image_path)
            plt.figure(figsize=(12, 6))
            
            # Imagem
            plt.subplot(1, 2, 1)
            plt.imshow(img)
            plt.title("Imagem de Entrada")
            plt.axis('off')
            
            # Gráfico de predições
            plt.subplot(1, 2, 2)
            breeds = [pred[0] for pred in predictions]
            confidences = [pred[1] for pred in predictions]
            
            bars = plt.barh(range(len(breeds)), confidences)
            plt.yticks(range(len(breeds)), breeds)
            plt.xlabel('Confiança')
            plt.title('Predições (Demo)')
            
            # Adicionar valores nas barras
            for i, (bar, conf) in enumerate(zip(bars, confidences)):
                plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                        f'{conf:.3f}', ha='left', va='center')
            
            plt.tight_layout()
            plt.savefig('../logs/demo_prediction.png', dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"Erro na visualização: {e}")

def main():
    """Função principal da demonstração"""
    print("🐶 DEMONSTRAÇÃO: Classificador de Raças de Cães")
    print("=" * 50)
    print("Esta é uma versão simplificada para demonstração.")
    print("Para treinamento completo, resolva os problemas do TensorFlow.\n")
    
    # Criar diretório de logs se não existir
    os.makedirs('../logs', exist_ok=True)
    
    # Inicializar classificador
    classifier = SimpleDogClassifier()
    
    # Carregar informações do dataset
    train_dir = '../data/train'
    if os.path.exists(train_dir):
        print("Carregando informações do dataset...")
        classifier.load_dataset_info(train_dir)
    else:
        print("Dataset não encontrado. Criando dados de exemplo...")
        # Criar dados de exemplo
        classifier.breeds = ['golden_retriever', 'labrador', 'bulldog', 'poodle', 'german_shepherd']
        for breed in classifier.breeds:
            classifier.breed_features[breed] = {
                'mean_color': random.uniform(100, 200),
                'brightness': random.uniform(80, 180)
            }
    
    # Demonstração
    print("\n" + "=" * 50)
    print("DEMONSTRAÇÃO DE PREDIÇÃO")
    print("=" * 50)
    
    # Verificar se há imagens para teste
    test_images = []
    for root, dirs, files in os.walk('../data'):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                test_images.append(os.path.join(root, file))
                if len(test_images) >= 3:  # Limitar a 3 imagens
                    break
        if len(test_images) >= 3:
            break
    
    if test_images:
        print(f"Encontradas {len(test_images)} imagens para teste.")
        for i, img_path in enumerate(test_images[:2], 1):
            print(f"\n--- Teste {i} ---")
            classifier.demo_prediction(img_path)
    else:
        print("Nenhuma imagem encontrada para teste.")
        print("Para testar, adicione imagens nas pastas data/train/ ou data/validation/")
    
    print("\n" + "=" * 50)
    print("INSTRUÇÕES PARA VERSÃO COMPLETA")
    print("=" * 50)
    print("1. Resolva os problemas do TensorFlow (veja TROUBLESHOOTING.md)")
    print("2. Execute: python train.py")
    print("3. Use: python predict.py path/to/image.jpg")
    print("\nEsta demonstração mostra apenas o conceito básico.")

if __name__ == "__main__":
    main() 