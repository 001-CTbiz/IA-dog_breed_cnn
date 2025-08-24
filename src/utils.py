import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use backend não-interativo
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image
import random

def limit_images_per_class(data_dir, max_images_per_class=None):
    """
    Limita a quantidade de imagens por classe/diretório
    
    Args:
        data_dir: Diretório com as pastas de classes
        max_images_per_class: Número máximo de imagens por classe (None = sem limite)
    
    Returns:
        Lista de imagens selecionadas por classe
    """
    if max_images_per_class is None:
        return None  # Sem limite
    
    selected_images = {}
    
    for breed in os.listdir(data_dir):
        breed_path = os.path.join(data_dir, breed)
        if not os.path.isdir(breed_path):
            continue
            
        # Listar todas as imagens do diretório
        image_files = [f for f in os.listdir(breed_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Se há mais imagens que o limite, selecionar aleatoriamente
        if len(image_files) > max_images_per_class:
            selected_files = random.sample(image_files, max_images_per_class)
            print(f"  {breed}: {len(image_files)} → {len(selected_files)} imagens")
        else:
            selected_files = image_files
            print(f"  {breed}: {len(selected_files)} imagens (sem limite)")
        
        selected_images[breed] = selected_files
    
    return selected_images

def create_data_generators(train_dir, validation_dir, img_size, batch_size, 
                          augmentation=True, max_images_per_class=None):
    """
    Cria geradores de dados para treino e validação com limite de imagens
    """
    # Limitar imagens por classe se especificado
    train_images = limit_images_per_class(train_dir, max_images_per_class)
    val_images = limit_images_per_class(validation_dir, max_images_per_class)
    
    if augmentation:
        # Data augmentation para treino
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1./255)
    
    # Apenas rescale para validação
    validation_datagen = ImageDataGenerator(rescale=1./255)
    
    # Criar geradores
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, validation_generator

def plot_training_history(history, logs_dir):
    """
    Plota e salva gráficos do histórico de treinamento
    """
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Acurácia
        axes[0, 0].plot(history.history['accuracy'], label='Treino')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validação')
        axes[0, 0].set_title('Acurácia')
        axes[0, 0].set_xlabel('Época')
        axes[0, 0].set_ylabel('Acurácia')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Treino')
        axes[0, 1].plot(history.history['val_loss'], label='Validação')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Época')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate (se disponível)
        if 'lr' in history.history:
            axes[1, 0].plot(history.history['lr'])
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Época')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True)
        
        # Diferença entre treino e validação
        train_acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        diff = [t - v for t, v in zip(train_acc, val_acc)]
        axes[1, 1].plot(diff)
        axes[1, 1].set_title('Diferença (Treino - Validação)')
        axes[1, 1].set_xlabel('Época')
        axes[1, 1].set_ylabel('Diferença de Acurácia')
        axes[1, 1].grid(True)
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        
        plt.tight_layout()
        plt.savefig(os.path.join(logs_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.close()  # Fechar figura para liberar memória
        print("Gráficos de treinamento salvos com sucesso!")
        
    except Exception as e:
        print(f"Aviso: Erro ao salvar gráficos: {e}")
        print("O treinamento continuará sem os gráficos.")

def analyze_dataset(data_dir):
    """
    Analisa o dataset e retorna estatísticas
    """
    stats = {}
    total_images = 0
    
    for breed in os.listdir(data_dir):
        breed_path = os.path.join(data_dir, breed)
        if os.path.isdir(breed_path):
            num_images = len([f for f in os.listdir(breed_path) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            stats[breed] = num_images
            total_images += num_images
    
    print(f"Total de imagens: {total_images}")
    print(f"Número de raças: {len(stats)}")
    if len(stats) > 0:
        print(f"Média de imagens por raça: {total_images/len(stats):.1f}")
        print(f"Mínimo de imagens por raça: {min(stats.values())}")
        print(f"Máximo de imagens por raça: {max(stats.values())}")
    
    return stats

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Pré-processa uma imagem para predição
    """
    try:
        img = Image.open(image_path)
        img = img.resize(target_size)
        img_array = np.array(img)
        
        # Converter para RGB se necessário
        if len(img_array.shape) == 3 and img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
        
        # Normalizar
        img_array = img_array.astype('float32') / 255.0
        
        # Adicionar dimensão do batch
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        print(f"Erro ao pré-processar imagem {image_path}: {e}")
        return None

def predict_breed(model, image_path, class_names, top_k=5):
    """
    Faz predição de raça para uma imagem
    """
    try:
        # Pré-processar imagem
        img_array = preprocess_image(image_path)
        if img_array is None:
            return []
        
        # Fazer predição
        predictions = model.predict(img_array, verbose=0)
        
        # Obter top-k predições
        top_indices = np.argsort(predictions[0])[-top_k:][::-1]
        top_predictions = [(class_names[i], predictions[0][i]) for i in top_indices]
        
        return top_predictions
    except Exception as e:
        print(f"Erro na predição: {e}")
        return []

def visualize_predictions(model, image_paths, class_names, logs_dir, top_k=3):
    """
    Visualiza predições para múltiplas imagens
    """
    n_images = len(image_paths)
    fig, axes = plt.subplots(2, (n_images + 1) // 2, figsize=(15, 8))
    axes = axes.flatten()
    
    for i, image_path in enumerate(image_paths):
        # Carregar e mostrar imagem
        img = Image.open(image_path)
        axes[i].imshow(img)
        axes[i].axis('off')
        
        # Fazer predição
        predictions = predict_breed(model, image_path, class_names, top_k)
        
        # Mostrar predições
        title = f"Top {top_k} predições:\n"
        for j, (breed, prob) in enumerate(predictions):
            title += f"{j+1}. {breed}: {prob:.3f}\n"
        
        axes[i].set_title(title, fontsize=10)
    
    # Ocultar eixos extras
    for i in range(n_images, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(logs_dir, 'predictions.png'), dpi=300, bbox_inches='tight')
    plt.show()

def save_model_info(model, logs_dir, training_params):
    """
    Salva informações do modelo e parâmetros de treinamento
    """
    try:
        info = {
            'total_params': model.count_params(),
            'trainable_params': sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]),
            'non_trainable_params': sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights]),
            'training_params': training_params
        }
        
        with open(os.path.join(logs_dir, 'model_info.txt'), 'w') as f:
            f.write("=== INFORMAÇÕES DO MODELO ===\n\n")
            f.write(f"Total de parâmetros: {info['total_params']:,}\n")
            f.write(f"Parâmetros treináveis: {info['trainable_params']:,}\n")
            f.write(f"Parâmetros não treináveis: {info['non_trainable_params']:,}\n\n")
            f.write("=== PARÂMETROS DE TREINAMENTO ===\n\n")
            for key, value in training_params.items():
                f.write(f"{key}: {value}\n")
        
        print("Informações do modelo salvas com sucesso!")
        
    except Exception as e:
        print(f"Aviso: Erro ao salvar informações do modelo: {e}") 