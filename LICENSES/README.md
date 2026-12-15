# Lizenzhinweise zu den JevCoreML-Paketen

Die Hinweise gelten für die in `models-v3` angebotenen Dateien und die inhaltlich
gleichen Modell- und Tokenizerdateien in `models-v1` und `models-v2`.
Die [MIT-Lizenz des Projekts](../LICENSE) betrifft den eigenen Code. Bei Weitergabe eines
Modells oder Tokenizers müssen die jeweils zugehörigen Lizenztexte, Urhebervermerke und
Änderungshinweise erhalten bleiben. [NOTICE](../NOTICE) beschreibt die Umwandlung nach Core ML.

## Modelle

| Paket | Modell und Basis | Lizenztexte |
|---|---|---|
| `JevCoreML.mlpackage` und alle drei `Kev06B-*` | [kev-0.6b](https://huggingface.co/jaredpalmer/kev-0.6b/tree/dece6dba8d43f0f7ded45e9f5b9df12474d90843) auf [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) | Apache 2.0 für [kev](Apache-kev.txt) und [Qwen3](Apache-Qwen3.txt) |
| `Laya-EN-*` und `Laya-TD-*` | [laya](https://huggingface.co/convaiinnovations/laya/tree/ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5) auf [ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large/tree/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13) | Apache 2.0 für [laya](Apache-laya.txt) und [ModernBERT](Apache-ModernBERT.txt) |
| `Laya-ML-*` | [laya](https://huggingface.co/convaiinnovations/laya/tree/ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5) auf [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base/tree/c5955035435e2bf121cde7f3c8863ef52ff35d82) | [Apache 2.0 für laya](Apache-laya.txt) und [MIT für mmBERT](MIT-mmBERT.txt) |

Die Links zeigen die am 15. Dezember 2026 geprüften Quellstände. Für bereits
umgewandelte Gewichte lässt sich daraus kein genauer Build-Stand ableiten.

## Tokenizer

Die drei JSON-Dateien wurden einzeln per SHA-256 abgeglichen. Der englische Tokenizer
ist für English und Typed Decisions gleich. ModernBERT verwendet eine angepasste Version
des [OLMo-Tokenizers](https://arxiv.org/abs/2412.13663). Für [OLMo](https://huggingface.co/allenai/OLMo-1B-hf)
und [GPT-NeoX](https://huggingface.co/EleutherAI/gpt-neox-20b) ist [Apache 2.0](Apache-2.0.txt) ausgewiesen.

| Datei im ZIP | Geprüfte Quelle | SHA-256 |
|---|---|---|
| `tokenizer.json` | [jaredpalmer/kev-0.6b/tokenizer.json](https://huggingface.co/jaredpalmer/kev-0.6b/blob/dece6dba8d43f0f7ded45e9f5b9df12474d90843/tokenizer.json) | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| `laya-tokenizer-english.json` | [convaiinnovations/laya/tokenizer/tokenizer.json](https://huggingface.co/convaiinnovations/laya/blob/ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5/tokenizer/tokenizer.json) | `6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30` |
| `laya-tokenizer-multilingual.json` | [convaiinnovations/laya/multilingual/tokenizer/tokenizer.json](https://huggingface.co/convaiinnovations/laya/blob/ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5/multilingual/tokenizer/tokenizer.json) | `609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f` |

### Bedingungen für Gemma-Bestandteile

[mmBERT](https://huggingface.co/jhu-clsp/mmBERT-base) nennt Gemma 2 als Tokenizer.
Der Wortschatz von `laya-tokenizer-multilingual.json` stimmt mit dem von mmBERT überein.
Für das darin enthaltene Gemma-Material sind die [Gemma Terms of Use](Gemma/terms.md) verbindlich.
Die Nutzungsbeschränkungen aus Abschnitt 3.2 einschließlich der
[Gemma Prohibited Use Policy](Gemma/prohibited-use.md) sind Bestandteil der Nutzungs- und
Weitergabebedingungen für dieses Material. Bei Weitergabe gelten die Pflichten aus
Abschnitt 3.1, insbesondere zur Weitergabe der Bedingungen, zum [Hinweis](Gemma/Notice)
und zur Kennzeichnung eigener Änderungen. Maßgeblich sind die englischen Originaltexte.

Die Bedingungen für Gemma-Material gelten unabhängig von der MIT-Lizenz für mmBERT.
Sie betreffen hier den mehrsprachigen Tokenizer. Die ZIP-Dateien enthalten keine
Gemma-Modellgewichte.

## Herkunft der Lizenztexte

- [kev](https://github.com/jaredpalmer/kev/blob/3293aa87b21a121ea36939f684e740e9d1de9cc6/LICENSE), [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/LICENSE)
- [laya](https://github.com/NandhaKishorM/laya/blob/4f71f1ce525413573d9e3e83bbe7de76a05ae102/LICENSE), [ModernBERT](https://github.com/AnswerDotAI/ModernBERT/blob/c6d942312f1b0b24d423628b8e477a3e97c7038f/LICENSE), [mmBERT](https://github.com/JHU-CLSP/mmBERT/blob/3c25f01713dc73a013f0a67c5d4336c42345fd07/LICENSE)
- [Allgemeiner Text der Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Google veröffentlicht die [Gemma-Bedingungen](https://gemma.ai/resources/terms/) und die
  [Nutzungsrichtlinie](https://gemma.ai/resources/prohibited-use/). Für die Offline-Fassungen
  aus [Terms](https://github.com/google-gemma/docs/blob/f8aa2f19f5f1e9594a61f9112697fd22bcc9f3a7/docs/resources/terms.md) und [Policy](https://github.com/google-gemma/docs/blob/f8aa2f19f5f1e9594a61f9112697fd22bcc9f3a7/docs/resources/prohibited-use.md) wurden die Metadaten der Website
  entfernt und interne Verweise für die Verwendung außerhalb der Website angepasst.
