import os, smtplib, subprocess
from datetime import datetime
from email.message import EmailMessage
import json

mail = "ymig66048@gmail.com"
mdp = "rlga wmnl owbi yxmg"
now = datetime.now()
f = os.path.expanduser(f"~/photos/{now:%Y%m%d_%H%M%S}.jpg")

subprocess.run(["rpicam-still", "-o", f, "--nopreview"])

m = EmailMessage()
m["Subject"] = f"{now:%d/%m/%Y %H:%M:%S}"
m["From"], m["To"] = mail, mail
m.set_content("Nombre de victimes :\nEtat :\nLocalisation :")
m.add_attachment(
    open(f, "rb").read(),
    maintype="image",
    subtype="jpeg",
    filename=f"photo_{now:%H-%M-%S}.jpg",
)

donnees_victimes = {'Nombre de victimes' : 0,
                    '\'Etat' : 'Non secouru',
                    'Localisation' : (0, 0),
                    'Heure' : '0h00'}

with open("gestion_donnees/mail/victimes.json", 'w') as file:
    json.dump(donnees_victimes, file, indent=4)

with open("gestion_donnees/mail/victimes.json", "r") as file:
    data = json.load(file)
    data = json.dumps(data, indent=4, ensure_ascii=False).encode("utf-8")
    m.add_attachment(
        data,
        maintype="application",
        subtype="json",
        filename="victimes.json"
    )

with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
  s.login(mail, mdp)
  s.send_message(m)