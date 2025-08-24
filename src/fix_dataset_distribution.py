#!/usr/bin/env python3
"""
Script para corrigir a distribuição do dataset
Seguindo o padrão YOLO: 70% treino / 15% val / 15% teste
"""

import os
import shutil
import random
from pathlib import Path

def redistribute_dataset(data_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Redistribui o dataset para ter proporções balanceadas
    """
    
    print("🔄 REDISTRIBUINDO DATASET")
    print("=" * 50)
    
    # Verificar proporções
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.01:
        print("❌ Erro: As proporções devem somar 1.0")
        return False
    
    # Diretórios
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'validation')
    test_dir = os.path.join(data_dir, 'test')
    
    # Criar diretórios se não existirem
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Estatísticas antes
    print("📊 ESTATÍSTICAS ANTES DA REDISTRIBUIÇÃO:")
    print("-" * 40)
    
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
        n_train = int(len(images) * train_ratio)
        n_val = int(len(images) * val_ratio)
        n_test = len(images) - n_train - n_val  # Resto vai para teste
        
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
    
    # Verificar se as proporções estão corretas
    train_ratio_actual = train_count / total_after
    val_ratio_actual = val_count / total_after
    test_ratio_actual = test_count / total_after
    
    print(f"\n📊 PROPORÇÕES ATINGIDAS:")
    print(f"   🎯 Treino: {train_ratio_actual:.3f} (meta: {train_ratio:.3f})")
    print(f"   🎯 Validação: {val_ratio_actual:.3f} (meta: {val_ratio:.3f})")
    print(f"   🎯 Teste: {test_ratio_actual:.3f} (meta: {test_ratio:.3f})")
    
    if abs(train_ratio_actual - train_ratio) < 0.05 and \
       abs(val_ratio_actual - val_ratio) < 0.05 and \
       abs(test_ratio_actual - test_ratio) < 0.05:
        print("   ✅ Proporções atingidas com sucesso!")
    else:
        print("   ⚠️  Proporções ligeiramente diferentes da meta")
    
    return True

def main():
    """Função principal"""
    
    data_dir = '../data'
    
    print("🎯 CORREÇÃO DA DISTRIBUIÇÃO DO DATASET")
    print("=" * 60)
    print("📊 Meta: 70% treino / 15% validação / 15% teste")
    print("🎯 Objetivo: Alcançar acurácia similar ao YOLO")
    print()
    
    # Confirmar ação
    confirm = input("🚨 ATENÇÃO: Esta operação irá mover imagens entre diretórios.\n"
                   "⚠️  Faça backup antes de continuar!\n\n"
                   "Continuar? (s/n): ").strip().lower()
    
    if confirm != 's':
        print("❌ Operação cancelada.")
        return
    
    # Executar redistribuição
    if redistribute_dataset(data_dir):
        print(f"\n🎉 REDISTRIBUIÇÃO CONCLUÍDA!")
        print(f"   📁 Dataset reorganizado em: {data_dir}")
        print(f"   🎯 Agora você pode treinar com proporções balanceadas")
        print(f"   🚀 Espera-se acurácia similar ao YOLO!")
    else:
        print("❌ Erro durante a redistribuição.")

if __name__ == "__main__":
    main()
