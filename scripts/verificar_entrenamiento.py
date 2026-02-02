"""Script rápido para verificar estado del entrenamiento"""
from pathlib import Path

train_path = Path(r'd:\TraficLabPro\data\training_dataset')
runs_path = Path(r'd:\TraficLabPro\runs')

print("=== ESTADO DEL ENTRENAMIENTO ===")
print()

if train_path.exists():
    train_images = len(list((train_path / "train" / "images").glob("*.jpg")) + 
                       list((train_path / "train" / "images").glob("*.png")))
    val_images = len(list((train_path / "val" / "images").glob("*.jpg")) + 
                    list((train_path / "val" / "images").glob("*.png")))
    test_images = len(list((train_path / "test" / "images").glob("*.jpg")) + 
                    list((train_path / "test" / "images").glob("*.png")))
    
    print(f"[OK] Dataset de entrenamiento generado:")
    print(f"   Train: {train_images:,} imagenes")
    print(f"   Val: {val_images:,} imagenes")
    print(f"   Test: {test_images:,} imagenes")
    print()
    
    if (train_path / "data.yaml").exists():
        print("[OK] data.yaml creado")
    else:
        print("[ERROR] data.yaml NO encontrado")
else:
    print("[ERROR] Dataset de entrenamiento NO generado aun")

print()

if runs_path.exists():
    experiments = list(runs_path.glob("*/weights/best.pt"))
    if experiments:
        print(f"[OK] Experimentos encontrados: {len(experiments)}")
        for exp in experiments[:3]:
            print(f"   - {exp.parent.parent.name}")
    else:
        print("[INFO] No hay experimentos completados aun (entrenamiento en curso o no iniciado)")
else:
    print("[INFO] Directorio runs/ no existe aun")
