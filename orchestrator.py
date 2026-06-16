import time
import pandas as pd
import numpy as np
from isolation_forest_detector import VolumetricAnomalyDetector
from lstm_sequence_detector import TemporalSequenceDetector

# Pesos definidos dinamicamente pela infraestrutura de pontuação leve do artigo
W1, W2, W3 = 0.4, 0.4, 0.2
THRESHOLD_ATIVACAO_ML = 0.65

def calcular_risco_estatistico_leve(sys_dev, net_dev, file_dev):
    """Calcula R_t no espaço do usuário de forma ultra-leve antes de chamar a IA"""
    return (W1 * sys_dev) + (W2 * net_dev) + (W3 * file_dev)

def main_loop_simulado():
    # Inicializa os modelos de Machine Learning
    volumetric_detector = VolumetricAnomalyDetector()
    temporal_detector = TemporalSequenceDetector(sequence_length=10, num_unique_syscalls=5)
    
    # Simulação de dados de treinamento estáveis carregados
    data_treino = pd.DataFrame({
        'packet_count': np.random.normal(10, 2, 1000),
        'flow_duration': np.random.normal(5, 1, 1000),
        'syscall_rate': np.random.normal(50, 5, 1000),
        'file_mod_count': np.random.normal(2, 0.5, 1000)
    })
    volumetric_detector.fit(data_treino)

    print("\nOrquestrador Adaptativo em execução. Aguardando métricas do Kernel...")
    
    while True:
        # 1. Simulando telemetria em tempo real que chega do coletor Go/eBPF
        # Em um cenário real, esses dados viriam via gRPC ou tailing de um socket
        sys_deviation_rate = 0.3
        net_deviation_rate = 0.2
        file_deviation_rate = 0.1
        
        # 2. Executa a triagem rápida de custo computacional quase zero
        R_t = calcular_risco_estatistico_leve(sys_deviation_rate, net_deviation_rate, file_deviation_rate)
        print(f"[Monitor] Score de Triagem R_t: {R_t:.2f}")
        
        # 3. Decisão adaptativa se consome CPU com os modelos de IA ou não
        if R_t >= THRESHOLD_ATIVACAO_ML:
            print("⚠️ [Alerta] Risco preliminar elevado! Ativando inferência profunda de ML...")
            
            # Prepara métricas atuais para a Floresta de Isolamento
            amostra_atual = pd.DataFrame([[150, 45, 900, 40]], columns=['packet_count', 'flow_duration', 'syscall_rate', 'file_mod_count'])
            score_if = volumetric_detector.predict_risk_score(amostra_atual)
            
            # Simula uma sequência binária (One-hot encoded) de 10 syscalls suspeitas recebidas
            sequencia_syscalls = np.zeros((10, 5)) 
            sequencia_syscalls[2, 3] = 1.0 # Ex: Syscall crítica injetada na linha do tempo
            score_lstm = temporal_detector.evaluate_sequence(sequencia_syscalls)
            
            print(f"-> Resultado Isolation Forest: {score_if[0]:.4f}")
            print(f"-> Resultado Temporal LSTM: {score_lstm:.4f}")
            
            if score_if[0] > 0.8 or score_lstm > 0.85:
                print("🚨 [MITIGAÇÃO] Ataque de Tempo de Execução Confirmado no Contêiner!")
        else:
            print("✅ [Status] Contêiner operando em zona segura. Modelos de ML mantidos em modo de espera.")
            
        time.sleep(3)

if __name__ == "__main__":
    main_loop_simulado()