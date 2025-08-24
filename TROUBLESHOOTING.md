# 🔧 Guia de Solução de Problemas

## 🚨 Segmentation Fault

Se você está enfrentando um **segmentation fault** ao executar o projeto, isso geralmente indica um problema com o TensorFlow ou conflitos de dependências.

### 🔍 Diagnóstico

1. **Teste básico sem TensorFlow**:
   ```bash
   cd src
   python test_basic.py
   ```

2. **Se o teste básico passar mas falhar no TensorFlow**, o problema é específico do TensorFlow.

### 🛠️ Soluções

#### Solução 1: Reinstalar TensorFlow
```bash
# Desinstalar TensorFlow atual
pip uninstall tensorflow tensorflow-gpu

# Limpar cache
pip cache purge

# Reinstalar versão específica
pip install tensorflow==2.10.0
```

#### Solução 2: Usar Ambiente Virtual Limpo
```bash
# Criar novo ambiente virtual
python -m venv venv_clean
source venv_clean/bin/activate  # Linux/Mac
# ou
venv_clean\Scripts\activate     # Windows

# Instalar dependências básicas
pip install numpy matplotlib pillow

# Instalar TensorFlow
pip install tensorflow==2.10.0
```

#### Solução 3: Usar CPU-only TensorFlow
```bash
pip uninstall tensorflow tensorflow-gpu
pip install tensorflow-cpu==2.10.0
```

#### Solução 4: Verificar Compatibilidade do Sistema
- **macOS**: Verificar se está usando Python 3.8-3.10
- **Linux**: Verificar bibliotecas do sistema
- **Windows**: Verificar Visual C++ Redistributable

### 🐛 Problemas Comuns

#### Problema: "CUDA out of memory"
**Solução**: Reduzir batch size ou usar CPU
```python
BATCH_SIZE = 16  # Reduzir de 32 para 16
```

#### Problema: "ImportError: No module named 'tensorflow'"
**Solução**: Verificar instalação
```bash
pip list | grep tensorflow
python -c "import tensorflow; print(tensorflow.__version__)"
```

#### Problema: "Killed" durante treinamento
**Solução**: Reduzir uso de memória
```python
IMG_SIZE = 128  # Reduzir de 224 para 128
BATCH_SIZE = 8  # Reduzir batch size
```

### 🔄 Versão Alternativa

Se o TensorFlow continuar causando problemas, você pode usar uma versão simplificada do projeto que usa apenas NumPy e PIL para demonstração:

```bash
# Usar versão simplificada
python simple_demo.py
```

### 📞 Suporte

Se nenhuma das soluções funcionar:

1. **Verificar versão do Python**: `python --version`
2. **Verificar versão do pip**: `pip --version`
3. **Verificar sistema operacional**: `uname -a` (Linux/Mac) ou `systeminfo` (Windows)
4. **Criar issue** no repositório com essas informações

### 🎯 Teste Rápido

Para verificar se o ambiente está funcionando:

```bash
# Teste 1: Importações básicas
python -c "import numpy, matplotlib, PIL; print('OK')"

# Teste 2: TensorFlow
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"

# Teste 3: Keras
python -c "from tensorflow import keras; print('Keras OK')"
```

Se algum teste falhar, use as soluções acima. 