# Datasets, Upstream Model, and License Notices

## Upstream Base Models
- **Models:** [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B parameters, BF16, 4.29 GB) and [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M parameters, BF16, 912 MB)
- **Copyright & License:** Copyright Cohere / Cohere Labs, distributed under the Apache License, Version 2.0.
- **Derivative Work Notice:** `cohere_transcribe_2_cuckoo.sph`, `cohere_transcribe_2_nano_cuckoo.sph`, the SPH3V30 v3.0 container specification, the converter, and all inference engines (Apple MLX Metal, native CUDA C++17, pure CPU C++17) are distributed under the **Cuckoo Non-Commercial Research License v1.0** (see [`LICENSE`](LICENSE)). No patent license is granted for commercial use.

## Evaluation Benchmarks (Open ASR Leaderboard v1.18.2)
All evaluation datasets are downloaded dynamically at test time by `eval.py` and are not redistributed in this repository:

| Split | Dataset Source | Upstream License / Terms |
|---|---|---|
| `voxpopuli_cleaned_aa` | `hf-audio/open-asr-leaderboard` (`voxpopuli_cleaned_aa`, `test`) | CC0-1.0 |
| `earnings22_aa_chunked` | `ArtificialAnalysis/Earnings22-Cleaned-AA` & `Earnings22-Cleaned-AA-chunked` | CC-BY-SA-4.0 |
| `monsoon_en_in` | `VoiceArena/Monsoon_en_IN_test` | CC-BY-4.0 |
| `urgent2024` & `urgent2024_clean` | `hf-audio/open-asr-leaderboard` | Research / dataset-specific terms |
| `voice_code_bench` | `besimple-ai/voice-code-bench` (`rev bef2824`) | Apache-2.0 |
| `ami_cleaned` | `hf-audio/open-asr-leaderboard` (`ami_cleaned`, `test`) | CC-BY-4.0 |
| `gigaspeech_cleaned` | `hf-audio/open-asr-leaderboard` (`gigaspeech_cleaned`, `test`) | Apache-2.0 / GigaSpeech terms |
| `spgispeech` | `hf-audio/open-asr-leaderboard` (`spgispeech`, `test`) | Kensho / SPGISpeech Research License |
| 28-clip 14-language golden reference | `CohereLabs/cohere-transcribe-2.0` (`samples.json`) | Apache-2.0 |
