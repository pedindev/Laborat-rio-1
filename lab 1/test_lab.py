import torch
import matplotlib.pyplot as plt
import seaborn as sns
from attention import SelfAttention

def run_test():
    print("--- INICIANDO TESTE COM VISUALIZAÇÃO ---")

    # 1. Configuração (Simulando uma frase com 4 palavras)
    seq_len = 4
    d_model = 8
    d_k = 8
    
    # Input aleatório (Batch=1)
    x = torch.rand(1, seq_len, d_model)
    
    # Inicializa o modelo
    model = SelfAttention(d_model, d_k)
    
    # 2. Executa o Forward
    output, weights = model(x)
    
    print("Cálculo realizado com sucesso.")
    print(f"Shape dos Pesos: {weights.shape}") # Esperado: (1, 4, 4)

    # 3. Validação Matemática (Softmax)
    soma_linhas = weights.sum(dim=-1)
    if torch.allclose(soma_linhas, torch.ones_like(soma_linhas)):
        print("Validação Matemática: Aprovada (Soma Softmax = 1.0)")
    else:
        print("Validação Matemática: Falhou")

    # 4. Geração do Heatmap
    print("Gerando gráfico na tela...")
    
    matriz_atencao = weights[0].detach().numpy()
    
    labels = [f"Palavra {i+1}" for i in range(seq_len)]

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matriz_atencao, 
        xticklabels=labels, 
        yticklabels=labels, 
        annot=True,  
        cmap="Blues",
        fmt=".2f"      
    )
    
    plt.title("Visualização dos Pesos de Atenção (Self-Attention)")
    plt.xlabel("Key (Quem recebe atenção)")
    plt.ylabel("Query (Quem dá atenção)")
    plt.show()

if __name__ == "__main__":
    run_test()