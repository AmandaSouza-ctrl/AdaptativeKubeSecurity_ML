import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


def preparar_lid_ds_para_lstm(caminho_csv_lidds, seq_len=50):
    df = pd.read_csv(caminho_csv_lidds)
    
    # 1. Transformar nomes de syscalls (strings) em IDs numéricos (0 a N)
    df['syscall_id'] = df['syscall_name'].astype('category').cat.codes
    num_classes = df['syscall_id'].nunique()
    
    syscall_sequences = df['syscall_id'].values
    # 0 para normal, 1 para ataque (conforme a label do LID-DS)
    labels = df['label'].values 
    
    # 2. Criar as janelas deslizantes (Sliding Windows) usando a função que já temos
    detector_temp = TemporalSequenceDetector(sequence_length=seq_len, num_unique_syscalls=num_classes)
    X, y = detector_temp.transform_to_sequences(syscall_sequences, labels)
    
    # 3. Converter X para One-Hot Encoding para a LSTM processar corretamente
    X_one_hot = tf.one_hot(X, depth=num_classes).numpy()
    
    return X_one_hot, y, detector_temp


class TemporalSequenceDetector:
    def __init__(self, sequence_length=50, num_unique_syscalls=400):
        self.seq_len = sequence_length
        self.num_features = num_unique_syscalls
        self.model = self._build_model()

    def _build_model(self):
        """Replica a arquitetura de rede recorrente multicamadas do artigo"""
        model = Sequential([
            # Primeira camada LSTM capturando dependências de longo prazo
            LSTM(64, input_shape=(self.seq_len, self.num_features), return_sequences=True),
            Dropout(0.2),
            
            # Segunda camada LSTM para refinar o padrão sequencial
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            
            # Camada densa de classificação (0 = Seguro, 1 = Ataque/Anômalo)
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return model

    def transform_to_sequences(self, syscall_history, labels=None):
        """
        Transforma a lista contínua de syscalls em janelas deslizantes (Sliding Windows)
        Cada amostra será uma matriz tridimensional: [Amostras, Time_Steps, Features]
        """
        X, y = [], []
        for i in range(len(syscall_history) - self.seq_len):
            # Cria a janela temporal de tamanho fixo
            window = syscall_history[i:(i + self.seq_len)]
            X.append(window)
            if labels is not None:
                y.append(labels[i + self.seq_len])
                
        return np.array(X), np.array(y) if labels is not None else None

    def train(self, X_train, y_train, epochs=10, batch_size=64):
        """Treinamento supervisionado com os padrões do LID-DS ou CICIDS2018"""
        print("Iniciando treinamento da rede recorrente LSTM...")
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            verbose=1
        )
        return history

    def evaluate_sequence(self, current_sequence):
        """Retorna a probabilidade da sequência atual ser um ataque em andamento"""
        # Garante o formato correto de entrada (batch size de 1 amostra)
        input_data = np.expand_dims(current_sequence, axis=0)
        prediction = self.model.predict(input_data, verbose=0)
        return float(prediction[0][0])