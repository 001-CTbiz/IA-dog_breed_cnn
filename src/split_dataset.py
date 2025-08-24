#!/usr/bin/env python3
"""
Script para dividir automaticamente o dataset em treino e validação
Cria a estrutura necessária para o treinamento
"""

import os
import shutil
import random
from pathlib import Path

def split_dataset(train_dir, validation_dir, train_ratio=0.8, max_images_per_class=None):
    """
    Divide o dataset em treino e validação
    
    Args:
        train_dir: Diretório com todas as imagens organizadas por raça
        validation_dir: Diretório onde serão salvos os dados de validação
        train_ratio: Proporção de dados para treino (0.8 = 80% treino, 20% validação)
        max_images_per_class: Limite máximo de imagens por classe
    """
    
    print("🔄 DIVIDINDO DATASET EM TREINO E VALIDAÇÃO")
    print("=" * 50)
    
    # Criar diretório de validação se não existir
    os.makedirs(validation_dir, exist_ok=True)
    
    total_train_images = 0
    total_val_images = 0
    
    # Processar cada raça
    for breed in os.listdir(train_dir):
        breed_path = os.path.join(train_dir, breed)
        
        if not os.path.isdir(breed_path):
            continue
            
        print(f"\n📁 Processando: {breed}")
        
        # Listar todas as imagens da raça
        image_files = [f for f in os.listdir(breed_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if len(image_files) == 0:
            print(f"  ⚠️  Nenhuma imagem encontrada em {breed}")
            continue
        
        # Aplicar limite de imagens se especificado
        if max_images_per_class and len(image_files) > max_images_per_class:
            image_files = random.sample(image_files, max_images_per_class)
            print(f"  📊 Limitando a {max_images_per_class} imagens")
        
        # Embaralhar imagens para divisão aleatória
        random.shuffle(image_files)
        
        # Calcular quantas imagens para cada conjunto
        num_train = int(len(image_files) * train_ratio)
        num_val = len(image_files) - num_train
        
        # Dividir imagens
        train_images = image_files[:num_train]
        val_images = image_files[num_train:]
        
        # Criar diretórios
        train_breed_dir = os.path.join(train_dir, breed)
        val_breed_dir = os.path.join(validation_dir, breed)
        
        os.makedirs(val_breed_dir, exist_ok=True)
        
        # Mover imagens de validação
        for img_file in val_images:
            src_path = os.path.join(train_breed_dir, img_file)
            dst_path = os.path.join(val_breed_dir, img_file)
            shutil.move(src_path, dst_path)
        
        total_train_images += len(train_images)
        total_val_images += len(val_images)
        
        print(f"  ✅ {breed}: {len(train_images)} treino, {len(val_images)} validação")
    
    print(f"\n📊 RESUMO FINAL:")
    print(f"   Total de imagens de treino: {total_train_images}")
    print(f"   Total de imagens de validação: {total_val_images}")
    print(f"   Total geral: {total_train_images + total_val_images}")
    print(f"   Proporção: {train_ratio:.1%} treino, {(1-train_ratio):.1%} validação")
    
    return total_train_images, total_val_images

def create_minimal_validation(train_dir, validation_dir, images_per_class=2):
    """
    Cria um conjunto de validação mínimo para desenvolvimento
    
    Args:
        train_dir: Diretório de treino
        validation_dir: Diretório de validação
        images_per_class: Número de imagens por classe para validação
    """
    
    print("🔄 CRIANDO VALIDAÇÃO MÍNIMA PARA DESENVOLVIMENTO")
    print("=" * 50)
    
    # Criar diretório de validação
    os.makedirs(validation_dir, exist_ok=True)
    
    total_val_images = 0
    
    for breed in os.listdir(train_dir):
        breed_path = os.path.join(train_dir, breed)
        
        if not os.path.isdir(breed_path):
            continue
            
        print(f"\n📁 Processando: {breed}")
        
        # Listar imagens da raça
        image_files = [f for f in os.listdir(breed_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if len(image_files) == 0:
            print(f"  ⚠️  Nenhuma imagem encontrada em {breed}")
            continue
        
        # Selecionar imagens para validação
        num_val = min(images_per_class, len(image_files))
        val_images = random.sample(image_files, num_val)
        
        # Criar diretório de validação para a raça
        val_breed_dir = os.path.join(validation_dir, breed)
        os.makedirs(val_breed_dir, exist_ok=True)
        
        # Copiar imagens para validação
        for img_file in val_images:
            src_path = os.path.join(breed_path, img_file)
            dst_path = os.path.join(val_breed_dir, img_file)
            shutil.copy2(src_path, dst_path)
        
        total_val_images += len(val_images)
        print(f"  ✅ {breed}: {len(val_images)} imagens para validação")
    
    print(f"\n📊 RESUMO:")
    print(f"   Total de imagens de validação: {total_val_images}")
    print(f"   Imagens por classe: {images_per_class}")
    
    return total_val_images

def main():
    """Função principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Dividir dataset em treino e validação')
    parser.add_argument('--train-dir', default='../data/train', help='Diretório de treino')
    parser.add_argument('--validation-dir', default='../data/validation', help='Diretório de validação')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='Proporção para treino (0.8 = 80%)')
    parser.add_argument('--max-images', type=int, help='Máximo de imagens por classe')
    parser.add_argument('--minimal', action='store_true', help='Criar validação mínima (2 imagens/classe)')
    parser.add_argument('--images-per-class', type=int, default=2, help='Imagens por classe para validação mínima')
    
    args = parser.parse_args()
    
    if args.minimal:
        create_minimal_validation(args.train_dir, args.validation_dir, args.images_per_class)
    else:
        split_dataset(args.train_dir, args.validation_dir, args.train_ratio, args.max_images)

if __name__ == "__main__":
    main() 