"""
Script de Entrenamiento de Modelo de Comportamiento
====================================================

Pipeline completo de entrenamiento offline para modelo de clasificación por comportamiento.

Pipeline:
1. Cargar behavior_samples.parquet
2. Limpieza de outliers (remove o cap)
3. Split train/val/test (por video, opcionalmente estratificado)
4. Entrenar RandomForest (regularizado, class_weight balanced)
5. Evaluar métricas, matriz de confusión, importancia de features
6. Guardar modelo versionado
"""

import sys
import argparse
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
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        classification_report, confusion_matrix, precision_recall_fscore_support
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("ERROR: scikit-learn no está instalado. Instala con: pip install scikit-learn")

from utils.config_manager import get_base_path
from utils.behavior_database_manager import BehaviorDatabaseManager
from core.behavior_feature_extractor import BehaviorFeatureExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_dataset(db_manager: BehaviorDatabaseManager) -> Optional[pd.DataFrame]:
    """Carga dataset de comportamiento"""
    df = db_manager.load_dataset()
    if df is None:
        logger.error("No se pudo cargar el dataset")
        return None
    
    logger.info(f"Dataset cargado: {len(df)} muestras, {len(df.columns)} features")
    return df


def clean_outliers(df: pd.DataFrame, feature_columns: List[str], method: str = "remove") -> pd.DataFrame:
    """
    Trata outliers extremos usando IQR (3*IQR).
    
    Args:
        df: DataFrame con datos
        feature_columns: Lista de nombres de columnas de features
        method: "remove" = eliminar filas fuera de rango; "cap" = winsorizar (limitar al rango, no eliminar)
    
    Returns:
        DataFrame tratado
    """
    original_len = len(df)
    df = df.copy()
    
    for col in feature_columns:
        if col not in df.columns:
            continue
        
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:
            continue
        
        lower_bound = Q1 - 3 * IQR
        upper_bound = Q3 + 3 * IQR
        
        if method == "cap":
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        else:
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    
    if method == "remove":
        removed = original_len - len(df)
        if removed > 0:
            logger.info(f"Outliers removidos: {removed} muestras ({removed/original_len*100:.1f}%)")
    else:
        logger.info("Outliers limitados (cap/winsorize), sin eliminar filas")
    
    return df


def split_by_video(
    df: pd.DataFrame,
    video_col: str = 'video_id',
    class_col: str = 'class_id',
    stratify: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide dataset por video para evitar leakage. Opcionalmente estratifica
    por la clase predominante de cada video para mantener proporción de clases.
    
    Args:
        df: DataFrame con datos
        video_col: Nombre de columna con ID de video
        class_col: Nombre de columna con clase (para estratificación)
        stratify: Si True, estratificar por clase predominante por video
        random_state: Semilla para reproducibilidad
    
    Returns:
        (train_df, val_df, test_df)
    """
    if video_col not in df.columns:
        logger.warning(f"Columna '{video_col}' no encontrada, usando split aleatorio")
        train_df, temp_df = train_test_split(df, test_size=0.3, random_state=random_state)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=random_state)
        return train_df, val_df, test_df
    
    unique_videos = np.array(df[video_col].unique().tolist())
    
    if stratify and class_col in df.columns:
        # Clase predominante por video (moda de class_id por video)
        video_labels = df.groupby(video_col)[class_col].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0]
        )
        stratify_labels = np.array([video_labels[v] for v in unique_videos])
        try:
            train_videos, temp_videos = train_test_split(
                unique_videos,
                test_size=0.3,
                random_state=random_state,
                stratify=stratify_labels,
            )
            temp_labels = np.array([video_labels[v] for v in temp_videos])
            val_videos, test_videos = train_test_split(
                temp_videos,
                test_size=0.5,
                random_state=random_state,
                stratify=temp_labels,
            )
            logger.info("Split por video (estratificado por clase predominante)")
        except ValueError as e:
            logger.warning(f"Estratificación fallida ({e}), usando split aleatorio por video")
            stratify = False
    else:
        stratify = False
    
    if not stratify:
        train_videos, temp_videos = train_test_split(
            unique_videos, test_size=0.3, random_state=random_state
        )
        val_videos, test_videos = train_test_split(
            temp_videos, test_size=0.5, random_state=random_state
        )
    
    train_df = df[df[video_col].isin(train_videos)]
    val_df = df[df[video_col].isin(val_videos)]
    test_df = df[df[video_col].isin(test_videos)]
    
    logger.info(f"Split por video: {len(train_videos)} train, {len(val_videos)} val, {len(test_videos)} test")
    logger.info(f"Muestras: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
    
    return train_df, val_df, test_df


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_estimators: int = 100,
    max_depth: Optional[int] = 20,
    min_samples_leaf: int = 5,
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
) -> Tuple[RandomForestClassifier, Dict]:
    """
    Entrena modelo RandomForest (regularizado, class_weight balanced por defecto).
    
    Args:
        X_train, y_train: Entrenamiento
        X_val, y_val: Validación
        n_estimators: Número de árboles
        max_depth: Profundidad máxima (None = sin límite)
        min_samples_leaf: Mínimo de muestras por hoja
        class_weight: "balanced" para desbalance de clases, None para igual peso
        random_state: Semilla
    
    Returns:
        (modelo_entrenado, métricas)
    """
    logger.info(
        f"Entrenando RandomForest: n_estimators={n_estimators}, max_depth={max_depth}, "
        f"min_samples_leaf={min_samples_leaf}, class_weight={class_weight}"
    )
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_val)
    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_val, y_pred, average="weighted", zero_division=0)),
    }
    logger.info(
        f"Métricas en validación: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}"
    )
    return model, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrenar modelo de clasificación de comportamiento (RandomForest)."
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=20,
        help="Profundidad máxima del árbol (default: 20). None = sin límite (p. ej. 0 para desactivar).",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=5,
        help="Mínimo de muestras por hoja (default: 5).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Número de árboles (default: 100).",
    )
    parser.add_argument(
        "--outlier-method",
        choices=["remove", "cap"],
        default="remove",
        help="Tratamiento de outliers: remove = eliminar filas; cap = winsorizar (default: remove).",
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="No estratificar split por clase predominante por video.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Semilla para reproducibilidad (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_depth = args.max_depth if args.max_depth > 0 else None

    logger.info("=" * 60)
    logger.info("ENTRENAMIENTO DE MODELO DE COMPORTAMIENTO")
    logger.info("=" * 60)

    if not SKLEARN_AVAILABLE:
        logger.error("scikit-learn no está disponible. Instala con: pip install scikit-learn")
        return

    db_manager = BehaviorDatabaseManager()
    feature_extractor = BehaviorFeatureExtractor()

    logger.info("\n1. Cargando dataset...")
    df = load_dataset(db_manager)
    if df is None:
        return

    if "class_id" not in df.columns:
        logger.error("Dataset no tiene columna 'class_id'")
        return

    # Diagnóstico: conteo por clase
    class_counts = df["class_id"].value_counts().sort_index()
    logger.info("Conteo por clase_id (diagnóstico): %s", class_counts.to_dict())

    logger.info("\n2. Preparando features y labels...")
    feature_names = feature_extractor.get_feature_names()
    available_features = [f for f in feature_names if f in df.columns]
    missing_features = [f for f in feature_names if f not in df.columns]
    if missing_features:
        logger.warning("Features faltantes en dataset: %s", missing_features)
    if not available_features:
        logger.error("No hay features disponibles en el dataset")
        return

    logger.info(
        "Features: %d, Muestras: %d, Clases: %d",
        len(available_features),
        len(df),
        len(np.unique(df["class_id"])),
    )

    logger.info("\n3. Tratando outliers (método: %s)...", args.outlier_method)
    df_clean = clean_outliers(df.copy(), available_features, method=args.outlier_method)

    logger.info("\n4. Dividiendo dataset...")
    df_train, df_val, df_test = split_by_video(
        df_clean,
        video_col="video_id",
        class_col="class_id",
        stratify=not args.no_stratify,
        random_state=args.random_state,
    )

    X_train = df_train[available_features].values
    y_train = df_train["class_id"].values
    X_val = df_val[available_features].values
    y_val = df_val["class_id"].values
    X_test = df_test[available_features].values
    y_test = df_test["class_id"].values

    logger.info("\n5. Normalizando features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    logger.info("\n6. Entrenando modelo...")
    model, val_metrics = train_model(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        n_estimators=args.n_estimators,
        max_depth=max_depth,
        min_samples_leaf=args.min_samples_leaf,
        class_weight="balanced",
        random_state=args.random_state,
    )

    logger.info("\n7. Evaluando en test...")
    y_test_pred = model.predict(X_test_scaled)
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_test_pred)),
        "precision": float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0)),
    }
    logger.info(
        "Métricas en test: Accuracy=%.4f, F1=%.4f",
        test_metrics["accuracy"],
        test_metrics["f1"],
    )

    # Matriz de confusión y métricas por clase
    cm = confusion_matrix(y_test, y_test_pred)
    labels_unique = np.unique(np.concatenate([y_test, y_test_pred])).tolist()
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_test_pred, labels=labels_unique, average=None, zero_division=0
    )
    per_class_metrics = {
        int(l): {"precision": float(p), "recall": float(r), "f1": float(f)}
        for l, p, r, f in zip(labels_unique, prec, rec, f1)
    }
    feature_importances = {
        name: float(imp)
        for name, imp in zip(available_features, model.feature_importances_.tolist())
    }

    logger.info("\nReporte de clasificación (test):")
    print(classification_report(y_test, y_test_pred))

    logger.info("\n8. Guardando modelo versionado...")
    latest_version = db_manager.get_latest_version()
    if latest_version:
        version_num = int(latest_version[1:]) + 1
        new_version = f"v{version_num:03d}"
    else:
        new_version = "v001"

    feature_schema = {
        "feature_names": available_features,
        "feature_order": available_features,
        "n_features": len(available_features),
        "feature_importances": feature_importances,
    }

    metadata = {
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "n_classes": len(np.unique(df_clean["class_id"])),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels_unique,
        "n_estimators": args.n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "class_weight": "balanced",
        "outlier_method": args.outlier_method,
        "stratify_split": not args.no_stratify,
    }

    paths = db_manager.save_model(
        model=model,
        scaler=scaler,
        feature_schema=feature_schema,
        version=new_version,
        metadata=metadata,
    )

    logger.info("Modelo guardado: version %s", new_version)
    logger.info("   Modelo: %s", paths["model"])
    logger.info("   Scaler: %s", paths["scaler"])
    logger.info("   Schema: %s", paths["schema"])

    stats = {
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "n_features": len(available_features),
        "n_classes": len(np.unique(df_clean["class_id"])),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels_unique,
        "feature_importances": feature_importances,
    }
    db_manager.save_statistics(stats, new_version)

    logger.info("\n" + "=" * 60)
    logger.info("ENTRENAMIENTO COMPLETADO")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
