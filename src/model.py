import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50V2, EfficientNetB0
from tensorflow.keras.applications.resnet_v2 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

class DogBreedCNN(Model):
    """
    CNN customizada para classificação de raças de cães
    """
    
    def __init__(self, num_classes, img_size=224, backbone='resnet50', dropout_rate=0.5):
        super(DogBreedCNN, self).__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.backbone = backbone
        self.dropout_rate = dropout_rate
        
        # Escolher backbone
        if backbone == 'resnet50':
            self.base_model = ResNet50V2(
                include_top=False,
                weights='imagenet',
                input_shape=(img_size, img_size, 3)
            )
            self.preprocess_input = resnet_preprocess
        elif backbone == 'efficientnet':
            self.base_model = EfficientNetB0(
                include_top=False,
                weights='imagenet',
                input_shape=(img_size, img_size, 3)
            )
            self.preprocess_input = efficientnet_preprocess
        else:
            raise ValueError(f"Backbone '{backbone}' não suportado")
        
        # IMPORTANTE: Backbone TREINÁVEL por padrão para transfer learning
        self.base_model.trainable = True
        
        # Camadas de classificação
        self.global_avg_pool = layers.GlobalAveragePooling2D()
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dense1 = layers.Dense(512, activation='relu')
        self.batch_norm1 = layers.BatchNormalization()
        self.dropout2 = layers.Dropout(dropout_rate)
        self.dense2 = layers.Dense(256, activation='relu')
        self.batch_norm2 = layers.BatchNormalization()
        self.dropout3 = layers.Dropout(dropout_rate)
        self.output_layer = layers.Dense(num_classes, activation='softmax')
    
    def call(self, inputs, training=None):
        # Pré-processamento
        x = self.preprocess_input(inputs)
        
        # Backbone
        x = self.base_model(x, training=training)
        
        # Camadas de classificação
        x = self.global_avg_pool(x)
        x = self.dropout1(x, training=training)
        x = self.dense1(x)
        x = self.batch_norm1(x, training=training)
        x = self.dropout2(x, training=training)
        x = self.dense2(x)
        x = self.batch_norm2(x, training=training)
        x = self.dropout3(x, training=training)
        
        return self.output_layer(x)
    
    def unfreeze_backbone(self, num_layers=None):
        """
        Descongela as últimas camadas do backbone para fine-tuning
        """
        self.base_model.trainable = True
        
        if num_layers is not None:
            # Congelar todas as camadas exceto as últimas num_layers
            for layer in self.base_model.layers[:-num_layers]:
                layer.trainable = False
            print(f"Descongeladas as últimas {num_layers} camadas do backbone")
        else:
            print("Todas as camadas do backbone foram descongeladas")
    
    def get_model_summary(self):
        """
        Retorna um resumo do modelo
        """
        return self.summary()

class SimpleDogBreedCNN(Model):
    """
    CNN simples sem transfer learning para casos com poucos dados
    """
    
    def __init__(self, num_classes, img_size=224):
        super(SimpleDogBreedCNN, self).__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        
        # Camadas convolucionais
        self.conv1 = layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3))
        self.maxpool1 = layers.MaxPooling2D((2, 2))
        self.batch_norm1 = layers.BatchNormalization()
        
        self.conv2 = layers.Conv2D(64, (3, 3), activation='relu')
        self.maxpool2 = layers.MaxPooling2D((2, 2))
        self.batch_norm2 = layers.BatchNormalization()
        
        self.conv3 = layers.Conv2D(128, (3, 3), activation='relu')
        self.maxpool3 = layers.MaxPooling2D((2, 2))
        self.batch_norm3 = layers.BatchNormalization()
        
        self.conv4 = layers.Conv2D(256, (3, 3), activation='relu')
        self.maxpool4 = layers.MaxPooling2D((2, 2))
        self.batch_norm4 = layers.BatchNormalization()
        
        # Camadas densas
        self.flatten = layers.Flatten()
        self.dropout1 = layers.Dropout(0.5)
        self.dense1 = layers.Dense(512, activation='relu')
        self.dropout2 = layers.Dropout(0.5)
        self.dense2 = layers.Dense(256, activation='relu')
        self.dropout3 = layers.Dropout(0.5)
        self.output_layer = layers.Dense(num_classes, activation='softmax')
    
    def call(self, inputs, training=None):
        x = self.conv1(inputs)
        x = self.maxpool1(x)
        x = self.batch_norm1(x, training=training)
        
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.batch_norm2(x, training=training)
        
        x = self.conv3(x)
        x = self.maxpool3(x)
        x = self.batch_norm3(x, training=training)
        
        x = self.conv4(x)
        x = self.maxpool4(x)
        x = self.batch_norm4(x, training=training)
        
        x = self.flatten(x)
        x = self.dropout1(x, training=training)
        x = self.dense1(x)
        x = self.dropout2(x, training=training)
        x = self.dense2(x)
        x = self.dropout3(x, training=training)
        
        return self.output_layer(x)