"""
Script de Entrenamiento de Modelo LSTM para Comportamiento
===========================================================

Pipeline completo de entrenamiento offline para modelo LSTM de clasificación por comportamiento.

Pipeline:
1. Cargar behavior_samples.parquet
2. Preparar secuencias temporales (ventanas deslizantes)
3. Split train/val/test (por video, evitar leakage)
4. Entrenar LSTM con PyTorch
5. Evaluar métricas
6. Guardar modelo versionado (.pt)
"""

import sys
from pathlib import Path

# Agregar raíz del proyecto al path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("ERROR: PyTorch no está instalado. Instala con: pip install torch")

try:
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("ERROR: scikit-learn no está instalado. Instala con: pip install scikit-learn")

from utils.config_manager import get_base_path
from utils.behavior_database_manager import BehaviorDatabaseManager
from core.behavior_feature_extractor import BehaviorFeatureExtractor
from core.models.lstm_network import LSTMBehaviorNetwork, create_lstm_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrajectorySequenceDataset(Dataset):
    """Dataset para secuencias temporales de trayectorias"""
    
    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        """
        Args:
            sequences: Array [n_samples, seq_len, n_features]
            labels: Array [n_samples]
        """
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def load_dataset(db_manager: BehaviorDatabaseManager) -> Optional[pd.DataFrame]:
    """Carga dataset de comportamiento"""
    df = db_manager.load_dataset()
    if df is None:
        logger.error("No se pudo cargar el dataset")
        return None
    
    logger.info(f"Dataset cargado: {len(df)} muestras, {len(df.columns)} features")
    return df


def prepare_sequences(df: pd.DataFrame, feature_names: List[str], 
                     seq_len: int = 10, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepara secuencias temporales desde el dataset
    
    Args:
        df: DataFrame con features y class_id
        feature_names: Lista de nombres de features
        seq_len: Longitud de secuencia (timesteps)
        stride: Stride para ventana deslizante
    
    Returns:
        Tuple (sequences, labels):
        - sequences: [n_samples, seq_len, n_features]
        - labels: [n_samples]
    """
    sequences = []
    labels = []
    
    # Agrupar por video_id y track_id para crear secuencias temporales
    if 'video_id' in df.columns and 'track_id' in df.columns:
        grouped = df.groupby(['video_id', 'track_id'])
    elif 'track_id' in df.columns:
        grouped = df.groupby('track_id')
    else:
        # Si no hay agrupación, crear secuencias secuenciales
        logger.warning("No hay track_id o video_id, creando secuencias secuenciales")
        grouped = [(None, df)]
    
    for group_key, group_df in grouped:
        group_df = group_df.sort_values('frame' if 'frame' in group_df.columns else group_df.index)
        
        # Extraer features y labels
        group_features = group_df[feature_names].values
        group_labels = group_df['class_id'].values
        
        # Crear ventanas deslizantes
        for i in range(0, len(group_features) - seq_len + 1, stride):
            seq = group_features[i:i+seq_len]
            label = group_labels[i+seq_len-1]  # Label del último timestep
            
            sequences.append(seq)
            labels.append(label)
    
    sequences = np.array(sequences, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    
    logger.info(f"Secuencias preparadas: {len(sequences)} muestras, shape: {sequences.shape}")
    return sequences, labels


def split_by_video(df: pd.DataFrame, video_col: str = 'video_id', 
                  train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide dataset por video (evita leakage)
    
    Args:
        df: DataFrame con datos
        video_col: Columna con ID de video
        train_ratio: Proporción de entrenamiento
        val_ratio: Proporción de validación
    
    Returns:
        Tuple (df_train, df_val, df_test)
    """
    if video_col not in df.columns:
        logger.warning(f"Columna {video_col} no encontrada, usando split aleatorio")
        train_df, temp_df = train_test_split(df, test_size=1-train_ratio, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=1-val_ratio/(1-train_ratio), random_state=42)
        return train_df, val_df, test_df
    
    # Obtener videos únicos
    unique_videos = df[video_col].unique()
    np.random.shuffle(unique_videos)
    
    # Dividir videos
    n_videos = len(unique_videos)
    n_train = int(n_videos * train_ratio)
    n_val = int(n_videos * val_ratio)
    
    train_videos = unique_videos[:n_train]
    val_videos = unique_videos[n_train:n_train+n_val]
    test_videos = unique_videos[n_train+n_val:]
    
    # Filtrar DataFrames
    train_df = df[df[video_col].isin(train_videos)]
    val_df = df[df[video_col].isin(val_videos)]
    test_df = df[df[video_col].isin(test_videos)]
    
    logger.info(f"Split por video: {len(train_videos)} train, {len(val_videos)} val, {len(test_videos)} test")
    logger.info(f"Muestras: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
    
    return train_df, val_df, test_df


def train_lstm(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int = 50, learning_rate: float = 0.001,
              device: torch.device = None) -> Tuple[nn.Module, Dict]:
    """
    Entrena modelo LSTM
    
    Args:
        model: Modelo LSTM
        train_loader: DataLoader de entrenamiento
        val_loader: DataLoader de validación
        num_epochs: Número de épocas
        learning_rate: Learning rate
        device: Dispositivo (GPU/CPU)
    
    Returns:
        Tuple (modelo entrenado, métricas)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_val_acc = 0.0
    best_model_state = None
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    logger.info(f"Entrenando LSTM en {device}...")
    
    for epoch in range(num_epochs):
        # Entrenamiento
        model.train()
        train_loss = 0.0
        for sequences, labels in train_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validación
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences = sequences.to(device)
                labels = labels.to(device)
                
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = correct / total
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Guardar mejor modelo
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1}/{num_epochs}: "
                       f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    # Cargar mejor modelo
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    metrics = {
        'best_val_accuracy': best_val_acc,
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1]
    }
    
    return model, metrics


def main():
    """Función principal"""
    logger.info("=" * 60)
    logger.info("ENTRENAMIENTO DE MODELO LSTM DE COMPORTAMIENTO")
    logger.info("=" * 60)
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch no está disponible. Instala con: pip install torch")
        return
    
    if not SKLEARN_AVAILABLE:
        logger.error("scikit-learn no está disponible. Instala con: pip install scikit-learn")
        return
    
    # Inicializar componentes
    db_manager = BehaviorDatabaseManager()
    feature_extractor = BehaviorFeatureExtractor()
    
    # 1. Cargar dataset
    logger.info("\n1. Cargando dataset...")
    df = load_dataset(db_manager)
    if df is None:
        return
    
    # Verificar que tiene columnas necesarias
    if 'class_id' not in df.columns:
        logger.error("Dataset no tiene columna 'class_id'")
        return
    
    # 2. Preparar features
    logger.info("\n2. Preparando features...")
    feature_names = feature_extractor.get_feature_names()
    
    # Filtrar features que existen en el dataset
    available_features = [f for f in feature_names if f in df.columns]
    missing_features = [f for f in feature_names if f not in df.columns]
    
    if missing_features:
        logger.warning(f"Features faltantes en dataset: {missing_features}")
    
    if not available_features:
        logger.error("No hay features disponibles en el dataset")
        return
    
    logger.info(f"Features disponibles: {len(available_features)}")
    
    # 3. Preparar secuencias temporales
    logger.info("\n3. Preparando secuencias temporales...")
    sequences, labels = prepare_sequences(df, available_features, seq_len=10, stride=1)
    
    if len(sequences) == 0:
        logger.error("No se pudieron crear secuencias")
        return
    
    # 4. Split train/val/test (por video si es posible)
    logger.info("\n4. Dividiendo dataset...")
    if 'video_id' in df.columns:
        # Crear DataFrame temporal para split
        temp_df = pd.DataFrame({
            'video_id': [df.iloc[i % len(df)]['video_id'] if 'video_id' in df.columns else f"video_{i//100}" 
                        for i in range(len(sequences))],
            'class_id': labels
        })
        df_train, df_val, df_test = split_by_video(temp_df, video_col='video_id')
        
        train_indices = df_train.index.values
        val_indices = df_val.index.values
        test_indices = df_test.index.values
    else:
        # Split aleatorio
        from sklearn.model_selection import train_test_split
        train_indices, temp_indices = train_test_split(
            np.arange(len(sequences)), test_size=0.3, random_state=42
        )
        val_indices, test_indices = train_test_split(
            temp_indices, test_size=0.5, random_state=42
        )
    
    X_train = sequences[train_indices]
    y_train = labels[train_indices]
    X_val = sequences[val_indices]
    y_val = labels[val_indices]
    X_test = sequences[test_indices]
    y_test = labels[test_indices]
    
    logger.info(f"Split: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test")
    
    # 5. Normalizar features
    logger.info("\n5. Normalizando features...")
    # Reshape para normalizar: [n_samples * seq_len, n_features]
    n_samples, seq_len, n_features = X_train.shape
    X_train_flat = X_train.reshape(-1, n_features)
    X_val_flat = X_val.reshape(-1, n_features)
    X_test_flat = X_test.reshape(-1, n_features)
    
    scaler = StandardScaler()
    X_train_scaled_flat = scaler.fit_transform(X_train_flat)
    X_val_scaled_flat = scaler.transform(X_val_flat)
    X_test_scaled_flat = scaler.transform(X_test_flat)
    
    # Reshape de vuelta: [n_samples, seq_len, n_features]
    X_train_scaled = X_train_scaled_flat.reshape(n_samples, seq_len, n_features)
    X_val_scaled = X_val_scaled_flat.reshape(X_val.shape[0], seq_len, n_features)
    X_test_scaled = X_test_scaled_flat.reshape(X_test.shape[0], seq_len, n_features)
    
    # 6. Crear DataLoaders
    logger.info("\n6. Creando DataLoaders...")
    train_dataset = TrajectorySequenceDataset(X_train_scaled, y_train)
    val_dataset = TrajectorySequenceDataset(X_val_scaled, y_val)
    test_dataset = TrajectorySequenceDataset(X_test_scaled, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 7. Crear modelo LSTM
    logger.info("\n7. Creando modelo LSTM...")
    num_classes = len(np.unique(labels))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = create_lstm_model(
        input_size=n_features,
        hidden_size=128,
        num_layers=2,
        num_classes=num_classes,
        dropout=0.2,
        device=device
    )
    
    logger.info(f"Modelo LSTM creado: {n_features} features, {num_classes} clases, device: {device}")
    
    # 8. Entrenar modelo
    logger.info("\n8. Entrenando modelo LSTM...")
    trained_model, train_metrics = train_lstm(
        model, train_loader, val_loader,
        num_epochs=50,
        learning_rate=0.001,
        device=device
    )
    
    # 9. Evaluar en test
    logger.info("\n9. Evaluando en test...")
    trained_model.eval()
    y_test_pred = []
    y_test_true = []
    
    with torch.no_grad():
        for sequences, labels in test_loader:
            sequences = sequences.to(device)
            outputs = trained_model(sequences)
            _, predicted = torch.max(outputs, 1)
            y_test_pred.extend(predicted.cpu().numpy())
            y_test_true.extend(labels.numpy())
    
    test_metrics = {
        'accuracy': float(accuracy_score(y_test_true, y_test_pred)),
        'precision': float(precision_score(y_test_true, y_test_pred, average='weighted', zero_division=0)),
        'recall': float(recall_score(y_test_true, y_test_pred, average='weighted', zero_division=0)),
        'f1': float(f1_score(y_test_true, y_test_pred, average='weighted', zero_division=0))
    }
    
    logger.info(f"Métricas en test: Accuracy={test_metrics['accuracy']:.4f}, "
               f"F1={test_metrics['f1']:.4f}")
    
    # Reporte detallado
    logger.info("\nReporte de clasificación (test):")
    print(classification_report(y_test_true, y_test_pred))
    
    # 10. Guardar modelo versionado
    logger.info("\n10. Guardando modelo versionado...")
    
    # Generar nueva versión
    latest_version = db_manager.get_latest_version()
    if latest_version:
        # Incrementar versión
        version_num = int(latest_version[1:]) + 1
        new_version = f"v{version_num:03d}"
    else:
        new_version = "v001"
    
    # Crear feature schema
    feature_schema = {
        "feature_names": available_features,
        "feature_order": available_features,
        "n_features": len(available_features)
    }
    
    # Metadata
    metadata = {
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "n_classes": num_classes,
        "seq_len": seq_len,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "model_config": {
            "input_size": n_features,
            "hidden_size": 128,
            "num_layers": 2,
            "num_classes": num_classes,
            "dropout": 0.2
        }
    }
    
    # Guardar
    paths = db_manager.save_lstm_model(
        model=trained_model,
        scaler=scaler,
        feature_schema=feature_schema,
        version=new_version,
        metadata=metadata
    )
    
    logger.info(f"\n✅ Modelo LSTM guardado: versión {new_version}")
    logger.info(f"   - Modelo: {paths['model']}")
    logger.info(f"   - Scaler: {paths['scaler']}")
    logger.info(f"   - Schema: {paths['schema']}")
    
    # Guardar estadísticas
    stats = {
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "n_features": len(available_features),
        "n_classes": num_classes,
        "seq_len": seq_len,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics
    }
    db_manager.save_statistics(stats, new_version)
    
    logger.info("\n" + "=" * 60)
    logger.info("ENTRENAMIENTO LSTM COMPLETADO")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
