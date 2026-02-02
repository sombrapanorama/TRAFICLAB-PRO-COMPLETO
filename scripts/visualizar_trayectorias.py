#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualizar trayectorias desde PKL
=================================
Lee un archivo PKL con trayectorias (de contar_vehiculos_video --export-pkl
o de exportar_resultados_pkl) y las dibuja para verificación:
  - Gráfico 2D: todas las trayectorias en el plano (x,y), colores por clase.
  - Opcional: superponer sobre un frame del video (--overlay).

Dependencias (están en requirements.txt):
  - matplotlib: gráficos 2D (obligatorio).
  - opencv-python: solo si usas --overlay para superponer en un frame del video.
  Si falta algo: pip install matplotlib opencv-python  o  pip install -r requirements.txt
"""

import argparse
import pickle
import sys
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
except ImportError:
    print("❌ Falta matplotlib (gráficos). Está en requirements.txt.")
    print("   Instala: pip install matplotlib")
    print("   O todo el proyecto: pip install -r requirements.txt")
    sys.exit(1)

try:
    import cv2
except ImportError:
    cv2 = None  # Solo necesario para --overlay (superponer en video)


def load_pkl(pkl_path: Path):
    """Carga PKL y devuelve trayectorias, track_info y clases."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    trayectorias_raw = data.get("trayectorias", {})
    track_info_raw = data.get("track_info", {})
    if not trayectorias_raw:
        raise ValueError("El PKL no tiene 'trayectorias'")
    # Normalizar a lista de (x, y, frame)
    trajectories = {}
    for tid, points in trayectorias_raw.items():
        if isinstance(points[0], dict):
            trajectories[tid] = [(float(p["x"]), float(p["y"]), int(p.get("frame", 0))) for p in points]
        else:
            trajectories[tid] = [(float(p[0]), float(p[1]), int(p[2])) for p in points]
    return trajectories, track_info_raw, data.get("metadata", {})


def plot_2d_trajectories(trajectories, track_info, class_names=None, max_tracks=None,
                         output_path=None, title=None, show_ids=True, interactive=True):
    """
    Dibuja todas las trayectorias en un plano 2D (ejes en píxeles).
    Y invertido para que coincida con coordenadas de imagen.
    Si show_ids: anota cada trayectoria con "ID {tid}" (y clase).
    Si interactive y no output_path: click en una trayectoria muestra "ID: X, Clase: Y".
    """
    if not trajectories:
        print("No hay trayectorias para dibujar.")
        return False

    # Agrupar por clase para colores y leyenda
    by_class = {}
    for tid, traj in trajectories.items():
        if not traj:
            continue
        info = track_info.get(tid, {})
        cid = info.get("class_id", -1)
        name = (class_names or {}).get(cid, track_info.get(tid, {}).get("class_name", f"Clase {cid}"))
        if name not in by_class:
            by_class[name] = []
        by_class[name].append((tid, traj))

    # Limitar número de tracks por clase si hay muchos
    if max_tracks and sum(len(v) for v in by_class.values()) > max_tracks:
        kept = {}
        per_class = max(1, max_tracks // len(by_class)) if by_class else max_tracks
        for name, items in by_class.items():
            kept[name] = items[:per_class]
        by_class = kept

    fig, ax = plt.subplots(figsize=(14, 10))
    colors = list(mcolors.TABLEAU_COLORS) + list(mcolors.BASE_COLORS.values())
    color_idx = 0
    # Para selección por click: artista -> (tid, class_name)
    pickable_artists = []

    for name, items in by_class.items():
        color = colors[color_idx % len(colors)]
        color_idx += 1
        for tid, traj in items:
            xs = [p[0] for p in traj]
            ys = [p[1] for p in traj]
            line, = ax.plot(xs, ys, "-", color=color, linewidth=0.8, alpha=0.7, picker=5)
            pickable_artists.append((line, tid, name))
            if len(xs) >= 1:
                sc0 = ax.scatter(xs[0], ys[0], color=color, s=20, marker="o", zorder=5, picker=5)
                sc1 = ax.scatter(xs[-1], ys[-1], color=color, s=20, marker="s", zorder=5, picker=5)
                pickable_artists.append((sc0, tid, name))
                pickable_artists.append((sc1, tid, name))
            if show_ids and xs:
                mid = len(xs) // 2
                ax.annotate(f"ID {tid}", (xs[mid], ys[mid]), fontsize=6, color=color,
                            alpha=0.9, xytext=(4, 4), textcoords="offset points")

    ax.invert_yaxis()
    ax.set_xlabel("X (píxeles)")
    ax.set_ylabel("Y (píxeles)")
    ax.set_title(title or "Trayectorias por clase (verificación)")
    # Leyenda por clase
    from matplotlib.lines import Line2D
    legend_handles = []
    color_idx = 0
    for name in sorted(by_class.keys()):
        color = colors[color_idx % len(colors)]
        color_idx += 1
        n = len(by_class[name])
        legend_handles.append(Line2D([0], [0], color=color, linewidth=3, label=f"{name} ({n})"))
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")

    # Texto para mostrar selección (ID, Clase)
    sel_text = fig.text(0.5, 0.01, "Haz click en una trayectoria para ver ID y clase.",
                        ha="center", fontsize=9, wrap=True)
    artist_to_info = {}
    for art, tid, cname in pickable_artists:
        artist_to_info[art] = (tid, cname)

    def on_pick(event):
        artist = event.artist
        if artist in artist_to_info:
            tid, cname = artist_to_info[artist]
            sel_text.set_text(f"Seleccionado: ID {tid}, Clase: {cname}")
            fig.canvas.draw_idle()

    if interactive and not output_path:
        fig.canvas.mpl_connect("pick_event", on_pick)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Gráfico guardado: {output_path}")
    else:
        plt.show()
    plt.close()
    return True


def overlay_on_frame(video_path: Path, trajectories, track_info, frame_index=0,
                     max_tracks=80, output_path=None):
    """
    Dibuja las trayectorias sobre un frame del video (para ver contexto espacial).
    """
    if not cv2:
        print("❌ opencv-python no instalado; no se puede superponer en video.")
        return False
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ No se pudo abrir el video: {video_path}")
        return False
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("❌ No se pudo leer el frame.")
        return False

    # Frame en RGB para matplotlib
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame_rgb.shape[:2]

    fig, ax = plt.subplots(figsize=(w / 80, h / 80), dpi=80)
    ax.imshow(frame_rgb)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)

    # Colores por clase
    by_class = {}
    for tid, traj in trajectories.items():
        if not traj:
            continue
        info = track_info.get(tid, {})
        cid = info.get("class_id", -1)
        name = info.get("class_name", f"clase_{cid}")
        if name not in by_class:
            by_class[name] = []
        by_class[name].append((tid, traj))

    colors = list(mcolors.TABLEAU_COLORS)
    color_idx = 0
    drawn = 0
    for name, items in by_class.items():
        color = colors[color_idx % len(colors)]
        color_idx += 1
        for tid, traj in items:
            if max_tracks and drawn >= max_tracks:
                break
            xs = [p[0] for p in traj]
            ys = [p[1] for p in traj]
            ax.plot(xs, ys, "-", color=color, linewidth=1.2, alpha=0.8)
            if xs:
                ax.scatter(xs[0], ys[0], color=color, s=30, marker="o", zorder=5)
                ax.scatter(xs[-1], ys[-1], color=color, s=30, marker="s", zorder=5)
                ax.annotate(f"ID {tid}", (xs[0], ys[0]), fontsize=6, color=color,
                            alpha=0.9, xytext=(4, 4), textcoords="offset points")
            drawn += 1
        if max_tracks and drawn >= max_tracks:
            break

    ax.set_title(f"Trayectorias sobre frame {frame_index}")
    ax.axis("off")

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        print(f"💾 Overlay guardado: {output_path}")
    else:
        plt.show()
    plt.close()
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Visualizar trayectorias desde un PKL (verificación de conteo)"
    )
    parser.add_argument("pkl", help="Ruta al archivo .pkl con trayectorias")
    parser.add_argument("-o", "--output", default=None,
                        help="Guardar gráfico 2D aquí (ej. trayectorias.png)")
    parser.add_argument("--overlay", default=None,
                        help="Ruta del video para superponer trayectorias en un frame")
    parser.add_argument("--overlay-frame", type=int, default=0,
                        help="Frame del video para overlay (default: 0)")
    parser.add_argument("--overlay-out", default=None,
                        help="Guardar imagen de overlay aquí")
    parser.add_argument("--max-tracks", type=int, default=None,
                        help="Máximo de trayectorias a dibujar (por legibilidad)")
    parser.add_argument("--no-show", action="store_true",
                        help="No abrir ventana; solo guardar si se indica -o/--overlay-out")
    parser.add_argument("--no-ids", action="store_true",
                        help="No mostrar ID en cada trayectoria (menos clutter)")
    args = parser.parse_args()

    pkl_path = Path(args.pkl)
    if not pkl_path.is_absolute():
        pkl_path = PROJECT_ROOT / pkl_path
    if not pkl_path.exists():
        print(f"❌ No encontrado: {pkl_path}")
        return 1

    print("Cargando PKL...")
    try:
        trajectories, track_info, metadata = load_pkl(pkl_path)
    except Exception as e:
        print(f"❌ Error al cargar PKL: {e}")
        return 1

    n = len(trajectories)
    total_pts = sum(len(t) for t in trajectories.values())
    print(f"   Trayectorias: {n}, puntos totales: {total_pts}")

    # Nombres de clase desde track_info
    class_names = {}
    for tid, info in track_info.items():
        cid = info.get("class_id", -1)
        if cid not in class_names:
            class_names[cid] = info.get("class_name", f"clase_{cid}")

    show = not args.no_show
    out_2d = args.output
    if args.no_show and not out_2d:
        out_2d = str(pkl_path.with_suffix(".trayectorias.png"))
    out_overlay = args.overlay_out

    if args.overlay:
        video_path = Path(args.overlay)
        if not video_path.is_absolute():
            video_path = PROJECT_ROOT / video_path
        if video_path.exists():
            overlay_on_frame(
                video_path, trajectories, track_info,
                frame_index=args.overlay_frame,
                max_tracks=args.max_tracks or 80,
                output_path=out_overlay or (str(pkl_path.with_suffix(".overlay.png")) if not show else None),
            )
        else:
            print(f"⚠️ Video no encontrado: {video_path}")

    # Gráfico 2D siempre (o solo si no hicimos overlay)
    plot_2d_trajectories(
        trajectories, track_info,
        class_names=class_names,
        max_tracks=args.max_tracks,
        output_path=out_2d,
        title=f"Trayectorias ({n} tracks) - {pkl_path.name}",
        show_ids=not getattr(args, "no_ids", False),
        interactive=show and not out_2d,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
