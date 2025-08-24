#!/usr/bin/env python3
"""
CORREÇÃO URGENTE DO DATASET
Problema: Validação tem mais imagens que treino!
Solução: Redistribuir para 70/15/15
"""

import os
import shutil
import random
from pathlib import Path

def count_images_in_directory(directory):
    """Conta imagens em um diretório de forma robusta"""
    if not os.path.exists(directory):
        return 0
    
    count = 0
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                count += 1
    return count

def fix_dataset_urgent():
    """Corrige o dataset desbalanceado urgentemente"""
    
    print("🚨 CORREÇÃO URGENTE DO DATASET")
    print("=" * 50)
    print("❌ PROBLEMA: Validação > Treino!")
    print("✅ SOLUÇÃO: Redistribuir para 70/15/15")
    print()
    
    data_dir = Path('../data')
    train_dir = data_dir / 'train'
    val_dir = data_dir / 'validation'
    test_dir = data_dir / 'test'
    
    # Verificar se diretório de treino existe
    if not train_dir.exists():
        print("❌ ERRO: Diretório de treino não encontrado!")
        return False
    
    # Backup dos diretórios atuais
    print("🔄 Criando backup dos diretórios atuais...")
    if val_dir.exists():
        backup_val = data_dir / 'validation_backup'
        if backup_val.exists():
            shutil.rmtree(backup_val)
        shutil.move(str(val_dir), str(backup_val))
        print(f"   ✅ Backup validação: {backup_val}")
    
    if test_dir.exists():
        backup_test = data_dir / 'test_backup'
        if backup_test.exists():
            shutil.rmtree(backup_test)
        shutil.move(str(test_dir), str(backup_test))
        print(f"   ✅ Backup teste: {backup_test}")
    
    # Criar novos diretórios
    val_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)
    
    print("\n🔄 REDISTRIBUINDO DATASET...")
    print("-" * 40)
    
    total_processed = 0
    success_count = 0
    
    for breed_dir in train_dir.iterdir():
        if not breed_dir.is_dir():
            continue
            
        breed_name = breed_dir.name
        images = list(breed_dir.glob('*.jpg')) + list(breed_dir.glob('*.jpeg')) + list(breed_dir.glob('*.png'))
        
        if len(images) < 5:
            print(f"   ⚠️  {breed_name}: {len(images)} imagens (muito poucas, pulando)")
            continue
        
        # Calcular splits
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
        val_breed_dir = val_dir / breed_name
        test_breed_dir = test_dir / breed_name
        val_breed_dir.mkdir(exist_ok=True)
        test_breed_dir.mkdir(exist_ok=True)
        
        # Mover imagens
        for img in val_images:
            shutil.move(str(img), str(val_breed_dir / img.name))
        
        for img in test_images:
            shutil.move(str(img), str(test_breed_dir / img.name))
        
        total_processed += len(images)
        success_count += 1
        
        print(f"   ✅ {breed_name}: {len(train_images)} treino, {len(val_images)} val, {len(test_images)} teste")
    
    # Estatísticas finais com verificação de segurança
    print(f"\n📊 ESTATÍSTICAS APÓS CORREÇÃO:")
    print("-" * 40)
    
    train_count = count_images_in_directory(train_dir)
    val_count = count_images_in_directory(val_dir)
    test_count = count_images_in_directory(test_dir)
    
    total_after = train_count + val_count + test_count
    
    print(f"   🏷️  Classes processadas: {success_count}")
    print(f"   🖼️  Treino: {train_count}")
    print(f"   🖼️  Validação: {val_count}")
    print(f"   🖼️  Teste: {test_count}")
    print(f"   🖼️  Total: {total_after}")
    
    # Verificar se total é maior que zero antes de calcular porcentagens
    if total_after > 0:
        train_percent = (train_count / total_after) * 100
        val_percent = (val_count / total_after) * 100
        test_percent = (test_count / total_after) * 100
        
        print(f"   📊 Treino: {train_percent:.1f}%")
        print(f"   📊 Validação: {val_percent:.1f}%")
        print(f"   📊 Teste: {test_percent:.1f}%")
        
        # Verificar se está balanceado
        if (65 <= train_percent <= 75 and 
            10 <= val_percent <= 20 and 
            10 <= test_percent <= 20):
            print("   ✅ Dataset balanceado corretamente!")
            return True
        else:
            print("   ❌ Dataset ainda desbalanceado!")
            return False
    else:
        print("   ❌ ERRO: Total de imagens é zero!")
        return False

if __name__ == "__main__":
    fix_dataset_urgent()
