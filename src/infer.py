#!/usr/bin/env python3
"""
Script de inferência simples para classificação de raças de cães
Similar ao YOLO: python3 -m src.infer --weights model.keras --image image.jpg
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
import tensorflow as tf
from model import DogBreedCNN, SimpleDogBreedCNN

def load_class_names(logs_dir='../logs'):
    """Carrega os nomes das classes"""
    class_file = os.path.join(logs_dir, 'breed_classes.txt')
    if not os.path.exists(class_file):
        print(f"❌ Erro: Arquivo de classes não encontrado: {class_file}")
        return None
    
    class_names = []
    with open(class_file, 'r') as f:
        for line in f:
            if ':' in line:
                class_names.append(line.split(': ')[1].strip())
    
    return class_names

def preprocess_image(image_path, img_size=224):
    """Pré-processa a imagem para predição"""
    # Carregar e redimensionar imagem
    img = Image.open(image_path).convert('RGB')
    img = img.resize((img_size, img_size))
    
    # Converter para array numpy e normalizar
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def load_model(weights_path, num_classes, img_size=224):
    """Carrega o modelo treinado"""
    
    print(f"🧠 Carregando modelo de: {weights_path}")
    
    # Determinar tipo de modelo baseado no nome do arquivo
    if 'simple' in weights_path.lower():
        model = SimpleDogBreedCNN(num_classes=num_classes, img_size=img_size)
        print("✅ Modelo SimpleDogBreedCNN carregado")
    else:
        model = DogBreedCNN(num_classes=num_classes, img_size=img_size, backbone='resnet50')
        print("✅ Modelo DogBreedCNN carregado")
    
    # Construir modelo
    dummy_input = tf.random.normal((1, img_size, img_size, 3))
    _ = model(dummy_input)
    
    # Carregar pesos
    try:
        model.load_weights(weights_path)
        print("✅ Pesos carregados com sucesso!")
    except Exception as e:
        print(f"❌ Erro ao carregar pesos: {e}")
        return None
    
    return model

def predict(model, image_array, class_names, top_k=5):
    """Faz predição e retorna top-k resultados"""
    
    # Fazer predição
    predictions = model.predict(image_array, verbose=0)
    
    # Obter top-k predições
    top_indices = np.argsort(predictions[0])[-top_k:][::-1]
    
    results = []
    for i in top_indices:
        breed = class_names[i]
        prob = predictions[0][i]
        results.append((breed, prob))
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Inferência para classificação de raças de cães')
    parser.add_argument('--weights', type=str, required=True, help='Caminho para os pesos do modelo (.keras ou .h5)')
    parser.add_argument('--image', type=str, required=True, help='Caminho para a imagem de teste')
    parser.add_argument('--img-size', type=int, default=224, help='Tamanho da imagem (padrão: 224)')
    parser.add_argument('--top-k', type=int, default=5, help='Número de top predições (padrão: 5)')
    
    args = parser.parse_args()
    
    # Verificar se arquivos existem
    if not os.path.exists(args.weights):
        print(f"❌ Erro: Arquivo de pesos não encontrado: {args.weights}")
        return
    
    if not os.path.exists(args.image):
        print(f"❌ Erro: Imagem não encontrada: {args.image}")
        return
    
    # Carregar classes
    print("📚 Carregando classes...")
    class_names = load_class_names()
    if class_names is None:
        return
    
    print(f"✅ Classes carregadas: {len(class_names)} raças")
    
    # Carregar modelo
    model = load_model(args.weights, len(class_names), args.img_size)
    if model is None:
        return
    
    # Pré-processar imagem
    print(f"🖼️ Processando imagem: {args.image}")
    img_array = preprocess_image(args.image, args.img_size)
    
    # Fazer predição
    print("🔮 Fazendo predição...")
    results = predict(model, img_array, class_names, args.top_k)
    
    # Mostrar resultados
    print(f"\n🐕 PREDIÇÕES PARA: {os.path.basename(args.image)}")
    print("=" * 60)
    
    for i, (breed, prob) in enumerate(results, 1):
        # Destacar raças específicas
        if 'French_bulldog' in breed:
            icon = "🇫🇷"
            highlight = "***"
        elif 'Boston_bull' in breed:
            icon = "🇺🇸"
            highlight = "***"
        else:
            icon = "🐕"
            highlight = ""
        
        print(f"{i:2d}. {icon} {highlight}{breed}{highlight} {prob:.4f} ({prob*100:.2f}%)")
    
    print(f"\n🎯 PREDIÇÃO PRINCIPAL: {results[0][0]} ({results[0][1]*100:.2f}%)")
    
    # Análise específica French vs Boston
    french_prob = next((prob for breed, prob in results if 'French_bulldog' in breed), 0)
    boston_prob = next((prob for breed, prob in results if 'Boston_bull' in breed), 0)
    
    if french_prob > 0 or boston_prob > 0:
        print(f"\n📊 COMPARAÇÃO ESPECÍFICA:")
        print(f"   🇫🇷 French Bulldog: {french_prob:.4f} ({french_prob*100:.2f}%)")
        print(f"   🇺🇸 Boston Bull:    {boston_prob:.4f} ({boston_prob*100:.2f}%)")
        
        if french_prob > boston_prob:
            print(f"   ✅ Modelo identifica como FRENCH BULLDOG (+{(french_prob-boston_prob)*100:.2f}%)")
        elif boston_prob > french_prob:
            print(f"   ✅ Modelo identifica como BOSTON BULL (+{(boston_prob-french_prob)*100:.2f}%)")

if __name__ == "__main__":
    main()
