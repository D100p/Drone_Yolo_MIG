"""appli_victime — visionneuse légère des photos du dossier image_victime.

Pour chaque image : miniature cliquable, données EXIF (date/heure, géolocalisation
GPS) affichées en dessous, et un champ « Nombre de victimes » laissé vide
(à compléter plus tard, hors EXIF).

Deux onglets : « En attente » et « Secourues ». Le bouton « Victimes secourues »
d'une carte écrit "Etat": "secouru" dans le JSON de la détection et déplace la
carte vers l'onglet « Secourues » ; l'état persiste au rafraîchissement.

Lancement :
    python appli_victime.py                 # dossier image_victime (à côté du script)
    python appli_victime.py CHEMIN_DOSSIER  # un autre dossier d'images

Dépendance : Pillow (pip install Pillow). Tkinter est inclus avec Python :
aucune compilation nécessaire.
"""


from __future__ import annotations

import time
import os
import subprocess
import sys
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk
import math
import json

try:
    from PIL import ExifTags, Image, ImageOps, ImageTk
except ImportError:
    raise SystemExit("Pillow est requis pour lire les images et l'EXIF : pip install Pillow")


DOSSIER_PAR_DEFAUT = Path(__file__).resolve().parent / "image_victime"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".json"}

MINIATURE = (280, 190)   # taille max de la miniature (largeur, hauteur)
LARGEUR_CARTE = 320      # largeur d'une carte -> sert au calcul du nombre de colonnes
ESPACEMENT = 14

# Palette
FOND = "#eef1f5"
CARTE = "#ffffff"
BORDURE = "#d4d9e0"
TEXTE = "#1f2937"
SECONDAIRE = "#6b7280"
ACCENT = "#2563eb"
ACCENT_FONCE = "#1d4ed8"
POLICE = "Segoe UI"

INTERVALLE_RAFRAICHISSEMENT_MS = 30_000

# --------------------------------------------------------------------------- EXIF

def _dms_vers_degres(valeur, ref: str) -> float:
    """Convertit (degrés, minutes, secondes) EXIF en degrés décimaux signés."""
    degres = float(valeur[0]) + float(valeur[1]) / 60 + float(valeur[2]) / 3600
    if str(ref).upper() in ("S", "W"):
        degres = -degres
    return degres


def formater_date(brute) -> str | None:
    """'2025:11:20 14:32:10' -> '20/11/2025 à 14:32:10' (brut si format inconnu)."""
    if not brute:
        return None
    texte = str(brute)
    try:
        return datetime.strptime(texte, "%Y:%m:%d %H:%M:%S").strftime("%d/%m/%Y à %H:%M:%S")
    except ValueError:
        return texte


def formater_gps(gps: tuple[float, float]) -> str:
    lat, lon = gps
    return (f"{abs(lat):.6f}° {'N' if lat >= 0 else 'S'}, "
            f"{abs(lon):.6f}° {'E' if lon >= 0 else 'O'}")


def lire_exif(chemin: Path) -> dict:
    """Date/heure et GPS d'une image ; None si absents ou image illisible."""
    resultat = {"date": None, "date_brute": None, "gps": None}
    try:
        with Image.open(chemin) as img:
            exif = img.getexif()
            sous_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    except Exception:
        return resultat
    # DateTimeOriginal (36867), sinon DateTimeDigitized (36868), sinon DateTime (306)
    brute = sous_ifd.get(36867) or sous_ifd.get(36868) or exif.get(306)
    resultat["date_brute"] = str(brute) if brute else None
    resultat["date"] = formater_date(brute)
    gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
    lat, lat_ref = gps_ifd.get(2), gps_ifd.get(1)
    lon, lon_ref = gps_ifd.get(4), gps_ifd.get(3)
    if lat and lon and lat_ref and lon_ref:
        resultat["gps"] = (_dms_vers_degres(lat, lat_ref), _dms_vers_degres(lon, lon_ref))
    return resultat


def _persister_etat(chemin_json: Path, data: dict, etat: str) -> None:
    """Écrit l'état ('en_attente' / 'secouru') dans le JSON associé à la détection.

    Travaille sur une copie de `data` pour ne pas modifier le dict en mémoire
    (où 'Heure' est un datetime après lister_images).
    """
    copie = dict(data)
    heure = copie.get('Heure')
    if isinstance(heure, datetime):
        copie['Heure'] = heure.strftime("%Y-%m-%d-%H-%M-%S")
    copie['Etat'] = etat
    with open(chemin_json, 'w', encoding='utf-8') as f:
        json.dump(copie, f, indent=4, ensure_ascii=False)


def score(heure, nb_victimes) -> float:
    '''
    Ajoute un score dans [0, 1[ à chaque image en fonction de l'heure et de nb_victimes
    '''
    current_time = datetime.now()
    detla_t = (current_time - datetime.strptime(heure, "%Y-%m-%d-%H-%M-%S")).total_seconds()
    score = (2/math.pi) * math.atan(detla_t/3600 * nb_victimes)
    return score

def lister_images(dossier: Path) -> list[tuple[Path, Path, dict, float, dict]]:
    """Images du dossier triées par score.

    Chaque élément : (chemin_image, chemin_json, exif, score, data).
    """
    images = []
    for sous_dossier in dossier.iterdir():
        if not sous_dossier.is_dir():
            continue
        chm, chemin_json, data = Path(''), None, {}
        heure, nb_victimes = '', 0
        for chemin in sorted(sous_dossier.iterdir()):
            if chemin.is_file() and chemin.suffix.lower() in EXTENSIONS:
                if chemin.suffix.lower() == '.json':
                    chemin_json = chemin
                    with open(chemin, encoding='utf-8') as file:
                        data = json.load(file)
                        heure = data['Heure']
                        data['Heure'] = datetime.strptime(data['Heure'], "%Y-%m-%d-%H-%M-%S")
                        nb_victimes = data['Nombre de victimes']
                else:
                    chm = chemin
        if chemin_json is None or str(chm) == '.':
            continue  # sous-dossier sans JSON ou sans image : ignoré
        images.append((chm, chemin_json, lire_exif(chm), score(heure, nb_victimes), data))
    images.sort(key=lambda t: (t[3], t[2]["date_brute"] or "", t[0].name), reverse=True)
    return images


# ------------------------------------------------------------------------Divers

def ouvrir_avec_systeme(chemin: Path) -> None:
    if sys.platform == "win32":
        os.startfile(chemin)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.run(["open", str(chemin)])
    else:
        subprocess.run(["xdg-open", str(chemin)])


# --------------------------------------------------------------------------- GUI

class AppliVictime(tk.Tk):
    def __init__(self, dossier: Path):
        super().__init__()
        try:
            self.iconbitmap(str(Path(__file__).resolve().parent / "img" / "Eye_of_Horus_bw.ico"))
        except tk.TclError:
            pass
        self.dossier = Path(dossier)
        self.cartes_attente: list[tk.Widget] = []
        self.cartes_archives: list[tk.Widget] = []
        self.geometry("1120x720")
        self.minsize(760, 500)
        self.configure(bg=FOND)

        self._configurer_styles()
        self._construire_interface()
        self.charger()
        self._job_rafraichissement = None
        self._dernier_scan = None
        self.protocol("WM_DELETE_WINDOW", self._quitter)
        self._planifier_rafraichissement()

        # Rechargement automatique toutes les x secondes

    def _planifier_rafraichissement(self) -> None:
        """(Re)planifie le prochain rafraîchissement auto (`after` est one-shot)."""
        if self._job_rafraichissement is not None:
            self.after_cancel(self._job_rafraichissement)
        self._job_rafraichissement = self.after(INTERVALLE_RAFRAICHISSEMENT_MS,
                                                 self._rafraichir_auto)

    def _rafraichir_auto(self) -> None:
        try:
            if self._dossier_a_change():      # évite de tout reconstruire inutilement
                self.charger()
        except Exception as exc:              # un refresh auto ne doit jamais tuer l'app
            print(f"Rafraîchissement auto ignoré : {exc}", file=sys.stderr)
        finally:
            self._planifier_rafraichissement()   # replanification même en cas d'erreur

    def _signature_dossier(self) -> tuple:
        """Empreinte rapide du contenu du dossier : (chemin relatif, taille, mtime)."""
        sig = []
        if self.dossier.is_dir():
            for p in sorted(self.dossier.rglob("*")):
                if p.is_file():
                    st = p.stat()
                    sig.append((str(p.relative_to(self.dossier)), st.st_size, st.st_mtime))
        return tuple(sig)

    def _dossier_a_change(self) -> bool:
        sig = self._signature_dossier()
        change = sig != self._dernier_scan
        self._dernier_scan = sig
        return change

    def _quitter(self) -> None:
        if self._job_rafraichissement is not None:
            self.after_cancel(self._job_rafraichissement)
        self.destroy()

    def _configurer_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")  # look un peu plus moderne que le thème par défaut
        except tk.TclError:
            pass
        style.configure("TFrame", background=FOND)
        style.configure("TLabel", background=FOND, foreground=TEXTE, font=(POLICE, 10))
        style.configure("Titre.TLabel", font=(POLICE, 18, "bold"), foreground=ACCENT)
        style.configure("SousTitre.TLabel", foreground=SECONDAIRE, font=(POLICE, 10))
        style.configure("TButton", font=(POLICE, 10), padding=(12, 6))
        style.configure("Accent.TButton", font=(POLICE, 10, "bold"),
                        foreground="white", background=ACCENT, padding=(14, 6))
        style.map("Accent.TButton",
                  background=[("active", ACCENT_FONCE), ("pressed", ACCENT_FONCE)])

    def _construire_interface(self) -> None:
        entete = ttk.Frame(self)
        entete.pack(fill="x", padx=18, pady=(14, 8))

        entete.columnconfigure(0, weight=1)
        ttk.Label(entete, text="Horus — Reconnaissance de personnes en détresse", style="Titre.TLabel").grid(row=0, column=0, sticky="w")
        # self.lbl_dossier = ttk.Label(entete, text=str(self.dossier), style="SousTitre.TLabel")
        # self.lbl_dossier.grid(row=1, column=0, sticky="w", pady=(2, 0))
        boutons = ttk.Frame(entete)
        boutons.grid(row=0, column=1, rowspan=2, sticky="e")
        ttk.Button(boutons, text="Choisir un dossier…",
                   command=self.choisir_dossier).pack(side="left", padx=4)
        ttk.Button(boutons, text="Rafraîchir", style="Accent.TButton",
                   command=self.charger).pack(side="left", padx=4)
        ttk.Button(boutons, text="Ouvrir le dossier",
                   command=lambda: ouvrir_avec_systeme(self.dossier)).pack(side="left", padx=4)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        self.onglet_attente = ttk.Frame(self.notebook)
        self.onglet_archives = ttk.Frame(self.notebook)
        self.notebook.add(self.onglet_attente, text="En attente")
        self.notebook.add(self.onglet_archives, text="Secourues")
        self.canvas_attente, self.interieur_attente = self._creer_zone_defilante(self.onglet_attente)
        self.canvas_archives, self.interieur_archives = self._creer_zone_defilante(self.onglet_archives)

        self.lbl_statut = ttk.Label(self, text="", style="SousTitre.TLabel", anchor="w")
        self.lbl_statut.pack(fill="x", padx=18, pady=(0, 10))

    def _creer_zone_defilante(self, parent) -> tuple[tk.Canvas, ttk.Frame]:
        """Canvas + scrollbar + frame intérieur défilant pour un onglet."""
        canvas = tk.Canvas(parent, bg=FOND, highlightthickness=0)
        barre = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=barre.set)
        barre.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        interieur = ttk.Frame(canvas)
        fenetre = canvas.create_window((0, 0), window=interieur, anchor="nw")
        interieur.bind("<Configure>",
                        lambda e, c=canvas: c.configure(scrollregion=c.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e, c=canvas, f=fenetre: (c.itemconfigure(f, width=e.width),
                                                    self._reorganiser()))
        canvas.bind("<MouseWheel>", self._molette)   # Windows / macOS
        canvas.bind("<Button-4>", self._molette)     # Linux : haut
        canvas.bind("<Button-5>", self._molette)     # Linux : bas
        return canvas, interieur

    # ------------------------------------------------------------------ contenu

    def charger(self) -> None:
        for carte in self.cartes_attente + self.cartes_archives:
            carte.destroy()
        self.cartes_attente = []
        self.cartes_archives = []
        self.title(f"Horus")
        # self.lbl_dossier.config(text=str(self.dossier))
        self.canvas_attente.yview_moveto(0)
        self.canvas_archives.yview_moveto(0)
        if not self.dossier.is_dir():
            self.lbl_statut.config(text=f"Dossier introuvable : {self.dossier}")
            return
        images = lister_images(self.dossier)
        attente = [t for t in images if t[4].get('Etat', 'en_attente') != 'secouru']
        archives = [t for t in images if t[4].get('Etat', 'en_attente') == 'secouru']
        if not images:
            ttk.Label(self.interieur_attente, style="SousTitre.TLabel", justify="center",
                      text="Aucune image dans ce dossier.\n"
                           "Ajoute des photos dans image_victime puis clique sur « Rafraîchir »."
                      ).grid(padx=40, pady=60)
        for chemin, chemin_json, exif, score_, data in attente:
            self.cartes_attente.append(self._creer_carte(
                self.interieur_attente, chemin, chemin_json, exif, data,
                urgency=math.floor(3*score_)))
        for chemin, chemin_json, exif, score_, data in archives:
            self.cartes_archives.append(self._creer_carte(
                self.interieur_archives, chemin, chemin_json, exif, data,
                urgency=math.floor(3*score_)))
        self._reorganiser()
        self._mettre_a_jour_onglets()
        self.lbl_statut.config(text=f"{len(attente)} en attente — {len(archives)} secourue(s) — {self.dossier}")

    def _creer_carte(self, parent, chemin: Path, chemin_json: Path, exif: dict, data, urgency=1) -> tk.Frame:
        secouru = data.get('Etat', 'en_attente') == 'secouru'
        if secouru:
            border_color = 'green'
        elif urgency == 0:
            border_color = 'yellow'
        elif urgency == 1:
            border_color = 'orange'
        else:
            border_color = 'red'
        carte = tk.Frame(parent, bg=border_color, highlightthickness=0, border=3)
        contenu = tk.Frame(carte, bg=CARTE, highlightthickness=0)
        contenu.pack(padx=1, pady=1, fill="both", expand=True)

        # Miniature (clic = ouvrir l'image en grand dans la visionneuse du système)
        photo = None
        try:
            with Image.open(chemin) as img:
                img = ImageOps.exif_transpose(img)  # respecte l'orientation EXIF
                img.thumbnail(MINIATURE, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
        except Exception:
            photo = None
        lbl_photo = tk.Label(contenu, bg=CARTE)
        if photo is not None:
            lbl_photo.config(image=photo, cursor="hand2")
            lbl_photo.image = photo  # conserve la référence (sinon l'image disparaît)
            lbl_photo.bind("<Button-1>", lambda e, p=chemin: ouvrir_avec_systeme(p))
        else:
            lbl_photo.config(text="(aperçu indisponible)", fg=SECONDAIRE, width=36, height=10)
        lbl_photo.pack(padx=10, pady=(10, 6))

        tk.Label(contenu, text=chemin.name, bg=CARTE, fg=TEXTE,
                 font=(POLICE, 10, "bold")).pack(padx=10, anchor="w")
        tk.Label(contenu, text=f"Temps depuis détection : {(datetime.now().replace(microsecond=0) - data['Heure'].replace(microsecond=0)) or 'non renseignée'}",
                 bg=CARTE, fg=SECONDAIRE, font=(POLICE, 9)).pack(padx=10, anchor="w", pady=(2, 0))

        if exif["gps"] or data['Localisation']:
            lat, lon = data['Localisation'] or exif["gps"]
            ligne_gps = tk.Frame(contenu, bg=CARTE)
            ligne_gps.pack(padx=10, anchor="w", pady=(2, 0))
            tk.Button(ligne_gps, text=f"GPS : {formater_gps([lat, lon])}", bg=CARTE, fg=ACCENT, bd=0,
                      cursor="hand2", font=(POLICE, 9, "underline"),
                      command=lambda la=lat, lo=lon:
                      webbrowser.open(f"https://www.google.com/maps?q={la},{lo}")
                      ).pack(side="left")
        else:
            tk.Label(contenu, text="GPS : non renseigné", bg=CARTE, fg=SECONDAIRE,
                     font=(POLICE, 9)).pack(padx=10, anchor="w", pady=(2, 0))

        # Description « nombre de victimes »
        tk.Frame(contenu, bg=BORDURE, height=1).pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(contenu, text="Nombre de victimes détectées :", bg=CARTE, fg=TEXTE,
                 font=(POLICE, 13, "bold")).pack(padx=10, anchor="w")
        tk.Label(contenu, text=str(data['Nombre de victimes']), bg=CARTE, fg='red',
                         font=(POLICE, 13, "bold")).pack(padx=10, anchor="w")

        def archive():
            self._basculer_secouru(carte, chemin, chemin_json, exif, data, urgency)

        # Bouton Victimes secourues
        bouton_archive = tk.Button(
            contenu,
            text="Remettre en attente" if secouru else "Victimes secourues",
            command=archive,
            bg="#d9ead3" if secouru else CARTE,
            fg="green" if secouru else TEXTE,
            font=(POLICE, 10, "bold"),
            cursor="hand2"
        )
        bouton_archive.pack(
            padx=10,
            pady=10,
            fill="x"
        )
        return carte

    def _basculer_secouru(self, carte: tk.Frame, chemin: Path, chemin_json: Path,
                        exif: dict, data, urgency: int) -> None:
        """Bascule l'état entre 'en_attente' et 'secouru' (persistance disque + onglet)."""
        secouru = data.get('Etat', 'en_attente') == 'secouru'
        nouvel_etat = 'en_attente' if secouru else 'secouru'
        liste_source = self.cartes_archives if secouru else self.cartes_attente
        liste_cible  = self.cartes_attente if secouru else self.cartes_archives
        zone_cible   = self.interieur_attente if secouru else self.interieur_archives

        _persister_etat(chemin_json, data, nouvel_etat)   # écrit "Etat" dans le JSON
        data['Etat'] = nouvel_etat
        if carte in liste_source:
            liste_source.remove(carte)
        carte.destroy()
        nouvelle = self._creer_carte(zone_cible, chemin, chemin_json, exif, data, urgency=urgency)
        liste_cible.append(nouvelle)
        self._reorganiser()
        self._mettre_a_jour_onglets()
        self.lbl_statut.config(text=f"{len(self.cartes_attente)} en attente — "
                                f"{len(self.cartes_archives)} secourue(s) — {self.dossier}")

    def _mettre_a_jour_onglets(self) -> None:
        self.notebook.tab(self.onglet_attente, text=f"En attente ({len(self.cartes_attente)})")
        self.notebook.tab(self.onglet_archives, text=f"Secourues ({len(self.cartes_archives)})")

    # ------------------------------------------------------------------ eventos

    def choisir_dossier(self) -> None:
        choix = filedialog.askdirectory(initialdir=str(self.dossier), title="Dossier d'images")
        if choix:
            self.dossier = Path(choix)
            self.charger()

    def _reorganiser(self) -> None:
        for canvas, cartes in ((self.canvas_attente, self.cartes_attente),
                               (self.canvas_archives, self.cartes_archives)):
            largeur = canvas.winfo_width()
            if largeur < 50:
                continue
            colonnes = max(1, largeur // (LARGEUR_CARTE + ESPACEMENT))
            for i, carte in enumerate(cartes):
                carte.grid(row=i // colonnes, column=i % colonnes,
                           padx=ESPACEMENT // 2, pady=ESPACEMENT // 2, sticky="n")

    def _molette(self, event) -> None:
        if event.num == 4:
            delta = -1
        elif event.num == 5:
            delta = 1
        else:
            delta = -1 if event.delta > 0 else 1
        event.widget.yview_scroll(delta, "units")


def main() -> None:
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else DOSSIER_PAR_DEFAUT
    AppliVictime(dossier).mainloop()


if __name__ == "__main__":
    main()
