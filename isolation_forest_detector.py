import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

caminho_csv = r"C:\Users\Elisa de Jesus\Downloads\Amanda"

def carregar_e_treinar_com_cicids2018(caminho_csv):
    # Carrega o CSV do dataset
    df = pd.read_csv(caminho_csv)
    
    # Mapeamento de colunas reais do CICIDS2018 correspondentes à telemetria de rede:
    # 'Tot Fwd Pkts' -> Contagem de pacotes
    # 'Flow Duration' -> Duração do fluxo
    # 'Flow Byts/s' -> Taxa de bytes (substituindo syscall_rate no perfil de rede)
    features_cicids = df[['Tot Fwd Pkts', 'Flow Duration', 'Flow Byts/s']].dropna()
    
    detector = VolumetricAnomalyDetector()
    
    # No artigo, o treino é feito APENAS com dados de tráfego normal (Benign)
    df_normal = df[df['Label'] == 'Benign']
    X_train = df_normal[['Tot Fwd Pkts', 'Flow Duration', 'Flow Byts/s']].values
    
    detector.scaler.fit(X_train)
    X_scaled = detector.scaler.transform(X_train)
    detector.model.fit(X_scaled)
    
    print("Isolation Forest treinada com sucesso usando dados reais do CICIDS2018!")
    return detector

class VolumetricAnomalyDetector:
    def __init__(self, contamination=0.05):
        # contamination representa a taxa esperada de falsos positivos/anomalias no dataset
        self.model = IsolationForest(
            n_estimators=150, 
            contamination=contamination, 
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        
    def prepare_data(self, df):
        """
        Alinha as features coletadas pelo eBPF conforme o artigo:
        [packet_count, flow_duration, syscall_rate, file_modification_count]
        """
        features = df[['packet_count', 'flow_duration', 'syscall_rate', 'file_mod_count']].values
        return features

    def fit(self, train_df):
        """Treina o modelo com dados estritamente normais (Perfil Baseline)"""
        X_train = self.prepare_data(train_df)
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled)
        print("Modelo Isolation Forest treinado com sucesso.")

    def predict_risk_score(self, current_df):
        """
        Retorna a pontuação de anomalia mapeada de forma contínua.
        O scikit-learn pontua de forma que valores mais negativos são mais anômalos.
        """
        X_test = self.prepare_data(current_df)
        X_scaled = self.scaler.transform(X_test)
        
        # score_samples fornece a medida de isolamento estrutural
        raw_scores = self.model.score_samples(X_scaled)
        
        # Normaliza o score invertido para uma escala de risco de 0.0 a 1.0
        risk_scores = 1.0 - (raw_scores + 1.0) / 2.0
        return np.clip(risk_scores, 0.0, 1.0)