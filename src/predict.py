import os
import sys
import argparse
from tensorflow.keras.models import load_model
from utils import predict_breed, preprocess_image
from model import DogBreedCNN, SimpleDogBreedCNN  # Importar classes customizadas
from PIL import Image
import matplotlib.pyplot as plt

def load_class_names(logs_dir):
    """Carrega os nomes das classes do arquivo de logs"""
    class_file = os.path.join(logs_dir, 'breed_classes.txt')
    if not os.path.exists(class_file):
        print(f"Erro: Arquivo de classes não encontrado: {class_file}")
        print("Execute o treinamento primeiro para gerar este arquivo.")
        return None
    
    class_names = []
    with open(class_file, 'r') as f:
        for line in f:
            class_names.append(line.split(': ')[1].strip())
    
    return class_names

def predict_single_image(model, image_path, class_names, top_k=5):
    """Faz predição para uma única imagem"""
    if not os.path.exists(image_path):
        print(f"Erro: Imagem não encontrada: {image_path}")
        return None
    
    print(f"Analisando imagem: {image_path}")
    predictions = predict_breed(model, image_path, class_names, top_k)
    
    print(f"\nTop {top_k} predições:")
    print("-" * 40)
    for i, (breed, prob) in enumerate(predictions, 1):
        print(f"{i}. {breed}: {prob:.3f} ({prob*100:.1f}%)")
    
    return predictions

def visualize_prediction(image_path, predictions, class_names):
    """Visualiza a predição com a imagem"""
    img = Image.open(image_path)
    
    plt.figure(figsize=(12, 6))
    
    # Imagem
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Imagem de Entrada")
    plt.axis('off')
    
    # Gráfico de barras das predições
    plt.subplot(1, 2, 2)
    breeds = [pred[0] for pred in predictions]
    probs = [pred[1] for pred in predictions]
    
    bars = plt.barh(range(len(breeds)), probs)
    plt.yticks(range(len(breeds)), breeds)
    plt.xlabel('Probabilidade')
    plt.title('Predições')
    
    # Adicionar valores nas barras
    for i, (bar, prob) in enumerate(zip(bars, probs)):
        plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{prob:.3f}', ha='left', va='center')
    
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Predição de raça de cão')
    parser.add_argument('image_path', help='Caminho para a imagem')
    parser.add_argument('--model', default='../models/cnn_dog_breed.h5', 
                       help='Caminho para o modelo treinado')
    parser.add_argument('--logs', default='../logs', 
                       help='Diretório de logs')
    parser.add_argument('--top_k', type=int, default=5, 
                       help='Número de top predições')
    parser.add_argument('--no_plot', action='store_true', 
                       help='Não mostrar visualização')
    
    args = parser.parse_args()
    
    # Verificar se o modelo existe
    if not os.path.exists(args.model):
        print(f"Erro: Modelo não encontrado: {args.model}")
        print("Execute o treinamento primeiro para gerar o modelo.")
        return
    
    # Carregar modelo
    print("Carregando modelo...")
    try:
        # Tentar carregar com custom_objects primeiro
        custom_objects = {'DogBreedCNN': DogBreedCNN, 'SimpleDogBreedCNN': SimpleDogBreedCNN}
        model = load_model(args.model, custom_objects=custom_objects)
        print("Modelo carregado com sucesso!")
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
        return
    
    # Carregar nomes das classes
    class_names = load_class_names(args.logs)
    if class_names is None:
        return
    
    print(f"Classes carregadas: {len(class_names)} raças")
    
    # Fazer predição
    predictions = predict_single_image(model, args.image_path, class_names, args.top_k)
    
    if predictions and not args.no_plot:
        try:
            visualize_prediction(args.image_path, predictions, class_names)
        except Exception as e:
            print(f"Erro ao visualizar predição: {e}")
            print("Use --no_plot para desabilitar a visualização.")

if __name__ == "__main__":
    main() 