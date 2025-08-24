#!/usr/bin/env python3
"""
Script para testar o modelo TensorFlow Lite exportado
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf

def test_tflite_model():
    """Testa o modelo TensorFlow Lite exportado"""
    
    print("🧪 TESTANDO MODELO TENSORFLOW LITE")
    print("=" * 50)
    
    # Caminhos
    tflite_path = '../mobile_models/dog_breed_classifier.tflite'
    test_image = '../data/test/IMG_2043.jpg'
    
    # Verificar se arquivos existem
    if not os.path.exists(tflite_path):
        print(f"❌ Modelo TFLite não encontrado: {tflite_path}")
        return
    
    if not os.path.exists(test_image):
        print(f"❌ Imagem de teste não encontrada: {test_image}")
        return
    
    try:
        # Carregar modelo TensorFlow Lite
        print("📱 Carregando modelo TensorFlow Lite...")
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        
        # Obter detalhes do modelo
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"✅ Modelo carregado com sucesso!")
        print(f"   📥 Input: {input_details[0]['shape']} ({input_details[0]['dtype']})")
        print(f"   📤 Output: {output_details[0]['shape']} ({output_details[0]['dtype']})")
        
        # Pré-processar imagem
        print(f"🖼️ Processando imagem: {test_image}")
        img = Image.open(test_image).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Normalizar (se necessário)
        if input_details[0]['dtype'] == np.float32:
            img_array = img_array / 255.0
        
        print(f"   📊 Imagem processada: {img_array.shape}")
        
        # Fazer predição
        print("🔮 Fazendo predição...")
        interpreter.set_tensor(input_details[0]['index'], img_array)
        interpreter.invoke()
        
        # Obter resultado
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"✅ Predição concluída!")
        print(f"   📊 Output shape: {output_data.shape}")
        print(f"   🎯 Probabilidades: {output_data[0][:5]}...")
        
        # Top-5 predições
        top_indices = np.argsort(output_data[0])[-5:][::-1]
        print(f"\n🏆 TOP-5 PREDIÇÕES:")
        print("-" * 40)
        
        for i, idx in enumerate(top_indices, 1):
            prob = output_data[0][idx]
            print(f"{i:2d}. Classe {idx:3d}: {prob:.4f} ({prob*100:.2f}%)")
        
        # Verificar se French Bulldog está no top
        french_bull_index = 93  # Baseado no arquivo de classes
        french_prob = output_data[0][french_bull_index]
        
        print(f"\n🇫🇷 FRENCH BULLDOG (Classe {french_bull_index}):")
        print(f"   📊 Probabilidade: {french_prob:.4f} ({french_prob*100:.2f}%)")
        
        if french_prob > 0.1:
            print("   ✅ Modelo identifica corretamente!")
        else:
            print("   ⚠️ Modelo tem baixa confiança")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro durante teste: {e}")
        return False

if __name__ == "__main__":
    test_tflite_model()
