#!/usr/bin/env python3
"""
Teste básico sem TensorFlow para identificar problemas
"""

def test_basic_imports():
    """Testa apenas importações básicas"""
    print("Testando importações básicas...")
    
    try:
        import os
        print("✓ os")
    except ImportError as e:
        print(f"✗ os: {e}")
        return False
    
    try:
        import sys
        print("✓ sys")
    except ImportError as e:
        print(f"✗ sys: {e}")
        return False
    
    try:
        import numpy as np
        print("✓ numpy")
    except ImportError as e:
        print(f"✗ numpy: {e}")
        return False
    
    try:
        import matplotlib
        print("✓ matplotlib")
    except ImportError as e:
        print(f"✗ matplotlib: {e}")
        return False
    
    try:
        from PIL import Image
        print("✓ PIL")
    except ImportError as e:
        print(f"✗ PIL: {e}")
        return False
    
    print("✓ Todas as importações básicas funcionaram!")
    return True

def test_tensorflow():
    """Testa TensorFlow separadamente"""
    print("\nTestando TensorFlow...")
    
    try:
        import tensorflow as tf
        print(f"✓ tensorflow {tf.__version__}")
        return True
    except ImportError as e:
        print(f"✗ tensorflow: {e}")
        return False
    except Exception as e:
        print(f"✗ Erro ao importar tensorflow: {e}")
        return False

def main():
    """Função principal"""
    print("=== TESTE BÁSICO ===\n")
    
    # Testar importações básicas
    if not test_basic_imports():
        print("\n❌ Falha nas importações básicas.")
        return
    
    # Testar TensorFlow separadamente
    if not test_tensorflow():
        print("\n❌ Falha no TensorFlow.")
        print("Tente reinstalar o TensorFlow:")
        print("pip uninstall tensorflow")
        print("pip install tensorflow==2.10.0")
        return
    
    print("\n✅ Todos os testes passaram!")

if __name__ == "__main__":
    main() 