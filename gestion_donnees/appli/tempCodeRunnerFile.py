if not hasattr(self, "_separateur_archive"):
            #     self._separateur_archive = tk.Frame(
            #         self.interieur,
            #         bg=self.interieur.cget("bg")
            #     )

            #     tk.Frame(
            #         self._separateur_archive,
            #         bg="green",
            #         height=2
            #     ).pack(fill="x", padx=10, pady=(12, 5))

            #     tk.Label(
            #         self._separateur_archive,
            #         text="VICTIMES SECOURUES",
            #         bg=self.interieur.cget("bg"),
            #         fg="green",
            #         font=(POLICE, 12, "bold")
            #     ).pack(pady=(0, 8))

            # # Afficher la séparation
            # if not self._separateur_archive.winfo_manager():
            #     self._separateur_archive.pack(
            #         fill="x",
            #         padx=10,
            #         pady=5
            #     )

            # # Déplacer la carte sous la séparation
            # carte.pack_forget()

            # carte.pack(
            #     after=self._separateur_archive,
            #     fill="x",
            #     padx=10,
            #     pady=5
            # )