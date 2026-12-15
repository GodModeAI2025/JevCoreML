# Models

Hier liegen die Core-ML-Modelle. Im Repo steht nur diese Datei, die Modelle selbst kommen aus
dem [GitHub-Release models-v3](https://github.com/GodModeAI2025/JevCoreML/releases/tag/models-v3).
Jeder Aufruf lädt auch alle drei Tokenizer. Die [Lizenzhinweise](#bei-der-weitergabe) gelten
für die jeweiligen Bestandteile.

```bash
scripts/fetch-models.sh          # laya, drei Checkpoints, rund 2,2 GB
scripts/fetch-models.sh kev      # kev, ein Paket für alle Längen, rund 1,1 GB
scripts/fetch-models.sh alle     # beides
```

| Datei | Modell | Eingabelängen | Fragen | Optionen | Größe |
|---|---|---|---|---|---|
| `Laya-EN-L512-K512-fp16.mlpackage` | laya, english | 128, 256, 512 | 1 | 512 | 805 MiB |
| `Laya-ML-L1024-K1024-fp16.mlpackage` | laya, multilingual | 128 bis 1024 | 1 | 1024 | 615 MiB |
| `Laya-TD-L1024-K1024-fp16.mlpackage` | laya, typed-decisions | 128 bis 1024 | 1 | 1024 | 805 MiB |
| `JevCoreML.mlpackage` | JevCoreML, alle Anwendungsfälle, Gewichte kev-0.6b | 128, 256, 512, 1024, 2048, 3072 | 8 je Durchlauf | 256 | 1,1 GiB |
| `laya-tokenizer-english.json` | Tokenizer für english und typed-decisions | | | | 3,6 MB |
| `laya-tokenizer-multilingual.json` | Tokenizer für multilingual | | | | 34 MB |
| `tokenizer.json` | Tokenizer für kev | | | | 11 MB |

Das gemeinsame kev-Paket wählt für jede Anfrage die kürzeste passende Eingabelänge.
Auch die drei älteren Zuschnitte sind in [models-v3](https://github.com/GodModeAI2025/JevCoreML/releases/tag/models-v3)
verfügbar. Du kannst sie für Vergleiche zusätzlich installieren.

```bash
JEV_WANT="Kev06B-Q4-fp16 Kev06B-L256-Q4-fp16 Kev06B-L1024-Q4K96-fp16" scripts/fetch-models.sh
```

## Bei der Weitergabe

Jedes ZIP enthält neben den Nutzdateien einen Ordner `JevCoreML-Licenses/` mit
[LICENSE](../LICENSE), [NOTICE](../NOTICE) und den [Lizenztexten](../LICENSES/README.md).
Die Modelle basieren auf kev, Qwen3, laya und ModernBERT (Apache 2.0) sowie mmBERT (MIT).
Für Gemma-Material im mehrsprachigen Tokenizer gelten zusätzlich die
[Gemma-Bedingungen](../LICENSES/Gemma/terms.md) einschließlich der
[Nutzungsbeschränkungen](../LICENSES/Gemma/prohibited-use.md).
Das Skript prüft die SHA-256-Summen der Downloads vor der Installation. Die beiden
älteren Releases enthalten keine eingebetteten Lizenztexte.
