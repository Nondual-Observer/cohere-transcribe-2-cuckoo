# Cohere Transcribe 2.0 Cuckoo (1,15 ГБ 2.15B и 288 МБ Nano)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Веса на Hugging Face](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[Спецификация .sph](docs/SPH_V30_COHERE_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовые модели:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2,15 млрд, Apache-2.0) и [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456 млн, Apache-2.0)  
> **Веса:** [Hugging Face](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) (`cohere_transcribe_2_cuckoo.sph`, `cohere_transcribe_2_nano_cuckoo.sph`)  
> **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007.

Cohere Transcribe 2.0 Cuckoo переводит обе версии модели распознавания речи Cohere Transcribe 2.0 (2,15 млрд параметров) и Cohere Transcribe 2.0 Nano (456 млн параметров, 14 языков) в автономные 4-битные контейнеры без дообучения и без калибровочного аудио. Внутри единого файла `.sph` хранятся сжатые веса, свёрнутые в FP64 нормы BatchNorm, точные FP32 мел-фильтры и полный словарь на 16 384 токена, а расчёты без 16-битной распаковки идут на Apple Silicon (MLX Metal), NVIDIA GPU (нативный CUDA C++17) и чистом CPU (C++17). Подробный разбор, структура скрытых каналов энкодера и полные протоколы приведены в [статье релиза](article/ARTICLE_RU.md).

![Спецификации моделей: 16-bit BF16, Cuckoo Nano и Cuckoo 2.15B](cards/card_cohere_cuckoo_01_specs_ru.png)

- **Память на GPU и CPU:** на NVIDIA Tesla T4 нативный движок CUDA C++17 сокращает пиковую видеопамять версии 2.15B в 3,48 раза: с 4,89 ГБ (официальный PyTorch FP16) до 1,41 ГБ. На Apple M1 Max против официального transformers 5.27 PyTorch MPS пиковая видеопамять падает в 3,33 раза для 2.15B (с 5,17 до 1,55 ГБ) и в 3,24 раза для Nano (с 1,85 до 0,57 ГБ). На чистом CPU C++17 (без видеокарты и без Python) расход ОЗУ снижается в 3,62 раза для 2.15B (с 5,02 до 1,39 ГБ) и в 3,21 раза для Nano (с 1,58 до 0,49 ГБ).

![Рабочая память на NVIDIA Tesla T4 и Apple M1 Max (RU)](cards/card_cohere_cuckoo_02_memory_ru.png)

- **Скорость работы и холодный старт:** на NVIDIA Tesla T4 нативный движок CUDA C++17 работает в 3,33 раза быстрее официального 16-bit PyTorch FP16 (49,7x против 14,9x реального времени) при загрузке в 39 раз быстрее (1,39 с вместо 54,3 с). На Apple M1 Max движок Cuckoo MLX обгоняет официальный PyTorch MPS FP16 в 2,05 раза на 2.15B (42,7x против 20,8x, и в 4,57 раза против штатного BF16 на 9,4x) и в 2,81 раза на Nano (108,6x против 38,6x, и в 4,02 раза против BF16 на 27,0x). На чистом CPU C++17 (8 потоков) Cuckoo быстрее штатного BF16 PyTorch в 3,26 раза на 2.15B (2,15x против 0,66x) и в 2,49 раза на Nano (7,59x против 3,05x, а на одном ядре 3,70x против 1,73x).

![Скорость GPU на NVIDIA Tesla T4 и Apple M1 Max (RU)](cards/card_cohere_cuckoo_03_speed_ru.png)

- **Память на чистом CPU (без GPU и без Python):** на процессоре Apple M1 Max против официального transformers 5.27 PyTorch BF16 автономный движок C++17 сокращает пиковое ОЗУ в 3,62 раза для 2.15B (с 5,02 до 1,39 ГБ) и в 3,21 раза для Nano (с 1,58 до 0,49 ГБ на 8 потоках и на 1 ядре).

![Рабочая память на чистом CPU C++17 (RU)](cards/card_cohere_cuckoo_06_cpu_memory_ru.png)

- **Скорость на чистом CPU (C++17 NEON / AVX2):** на 8 потоках без видеокарты Cuckoo 2.15B работает в 3,26 раза быстрее официального 16-bit PyTorch BF16 (2,15x против 0,66x), Nano быстрее в 2,49 раза (7,59x против 3,05x), а на одном ядре Cuckoo Nano быстрее в 2,14 раза (3,70x против 1,73x в 0,49 ГБ ОЗУ).

![Скорость на чистом CPU C++17 (RU)](cards/card_cohere_cuckoo_07_cpu_speed_ru.png)

- **Полные тесты Open ASR Leaderboard v1.18.2 (9 сплитов, 71 184 записи, 162,1 часа, 0% обрывов):** по всем 7 официальным открытым сплитам лидерборда data-free сборка Cuckoo 2.15B (1,15 ГБ) показывает среднюю ошибку 4,40% против 4,39% у 16-битного оригинала объёмом 4,30 ГБ (+0,01 п.п.), обходя 16-bit на VoxPopuli (1,31% против 1,34%), Earnings-22 (4,17% против 4,27%) и Monsoon (2,73% против 2,75%) при точной ничьей на 100-часовом SPGISpeech (1,98%). Сборка Cuckoo Nano (288 МБ) набирает 5,07% по тем же 7 сплитам на скорости 54 – 114x реального времени в Apple Silicon.

![Бенчмарки Open ASR Leaderboard v1.18.2 (RU)](cards/card_cohere_cuckoo_04_open_asr_ru.png)

- **Живая диалоговая речь и акценты (425 записей, 15 367 слов):** на едином стенде Apple M1 Max по трём открытым диалоговым корпусам (Monsoon-US, акценты LIVA и 41-минутные интервью CORAAL) Cuckoo 2.15B снижает среднюю ошибку на 0,17 п.п. ниже 16-битного оригинала (6,67% против 6,84%, ноль петель). Cuckoo Nano держит 7,77% против 7,66% у 16-bit Nano и обходит 16-bit Nano на CORAAL (8,45% против 8,50%). В стресс-тесте на 50 клипах тишины и шума без внешнего VAD версия 2.15B выдаёт чистую пустую строку на 48 из 50 записей (96%).

![Живая речь и акценты: 3 открытых набора (RU)](cards/card_cohere_cuckoo_05_conversational_ru.png)

## Сводка Open ASR Leaderboard v1.18.2 (100% сплиты, beam = 1)

| Сплит Open ASR (100%) | Записей | Аудио (ч) | Оригинал 16-bit 2.15B ↓ | **Cuckoo 2.15B (1,15 ГБ) ↓** | **Cuckoo Nano (288 МБ) ↓** | Петли (2.15B / Nano) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AMI-Cleaned | 7 715 | 7,98 | 6,52% | **6,54%** | 7,73% | 2 / **0** |
| Earnings-22-Cleaned-AA | 341 | 1,92 | 4,27% | **4,17%** | 5,07% | **0** / **0** |
| GigaSpeech-Cleaned | 18 757 | 35,14 | 7,11% | **7,15%** | 7,32% | 8 / 6 |
| SPGISpeech (режим clean) | 39 341 | 100,00 | 1,98% | **1,98%** | 2,18% | **0** / **0** |
| URGENT 2024 (шум) | 1 000 | 1,92 | 6,77% | **6,91%** | 8,70% | **0** / **0** |
| Monsoon Indian EN | 2 102 | 5,62 | 2,75% | **2,73%** | 2,89% | 4 / 4 |
| VoxPopuli-Cleaned-AA | 628 | 1,98 | 1,34% | **1,31%** | 1,60% | **0** / **0** |
| **Среднее по 7 открытым** | **69 884** | **154,56** | **4,39%** | **4,40%** | **5,07%** | **14 / 10** |
| URGENT 2024 Clean | 1 000 | 1,92 | н/д | **3,86%** | 4,21% | **0** / **0** |
| VoiceCodeBench (35 – 123 с) | 300 | 5,59 | н/д | **6,91%** | 7,49% | **0** / **0** |

*Официальный подсчёт Hugging Face Open ASR Leaderboard v1.18.2 (`kaldialign` со склейкой составных слов, штатный английский нормализатор, режим clean на SPGISpeech и verbatim на остальных сплитах по протоколу Cohere PR #325), жадный режим (beam = 1), ноль обрывов на лимите генерации по всем 142 368 прогонам. Полные протоколы приведены в [статье](article/ARTICLE_RU.md) и [`METRICS_CERTIFICATE.json`](verification/METRICS_CERTIFICATE.json).*

## Диалоговые корпуса и проверка на 14 языках

| Набор (100% сплит) | Записей | Метрика | 16-bit 2.15B ↓ | **Cuckoo 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo Nano ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Monsoon-US (диалоги) | 382 | WER | 2,96% | **2,90%** | 3,17% | 3,31% |
| LIVA Accented (3 акцента) | 39 | WER | 9,86% | **9,38%** | 11,30% | 11,54% |
| CORAAL DCB/VLD (41 мин) | 4 | WER | 7,69% | 7,73% | 8,50% | **8,45%** |
| **Среднее по 3 наборам** | **425** | **WER** | **6,84%** | **6,67%** | **7,66%** | **7,77%** |
| Эталон 28 клипов (14 языков) | 28 | CER к NeMo | 0,000% | 0,610% (21/28) | 0,000% | 0,451% (19/28) |

*Все 4 модели замерены в одинаковых условиях на Apple M1 Max в режиме verbatim с пунктуацией. Опциональный режим конвертера с калибровкой по Холецкому (`--h64-gptq`, 116 непересекающихся валидационных клипов) поднимает точное совпадение 2.15B на 14 языках до 25/28 (0,098% CER) и снижает среднюю ошибку на 3 диалоговых наборах до 6,61% (VoiceCodeBench 6,60%), но ухудшает деловые звонки Earnings-22 на +0,20 п.п.; поэтому в релиз выпущены полностью data-free контейнеры.*

## Файлы весов

| Файл | Базовая модель | Точный размер | Сжатие | SHA-256 |
| :--- | :--- | ---: | :---: | :--- |
| `cohere_transcribe_2_cuckoo.sph` | Cohere Transcribe 2.0 (2.15B) | 1,15 ГБ (1 147 592 631 байт) | 3,74x | `4a77e1b8c8781c91b4959d402816c40213741624c0a979781b829a0d23163eb4` |
| `cohere_transcribe_2_nano_cuckoo.sph` | Cohere Transcribe 2.0 Nano (456M) | 288 МБ (288 444 919 байт) | 3,16x | `fae08400c04b28dc55c6a8328d4cb53c324d7aed1b947282cb59b6fb2fc528d1` |

## Движки и быстрый старт

- **Apple Silicon (MLX Metal):** macOS с 8 – 16 ГБ ОЗУ, `pip install -r requirements-mlx.txt`, прямые Metal-ядра без распаковки.
- **NVIDIA GPU (CUDA C++17):** Linux или Windows от 2 ГБ VRAM (Nano) или от 4 ГБ VRAM (2.15B), сборка через `CMakeLists.txt` с CUDA Toolkit.
- **Чистый CPU (C++17, без GPU):** без Python, сборка через CMake для x86_64 (AVX2) и ARM64 (NEON), число потоков задаётся ключом `-t`.

```bash
# 1. Скачать контейнеры весов с Hugging Face (2.15B и/или Nano 456M)
huggingface-cli download Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo \
  cohere_transcribe_2_cuckoo.sph cohere_transcribe_2_nano_cuckoo.sph --local-dir .

# 2. Автономная проверка целостности и модульных тестов (0 GPU)
python3 verification/verify_repo_integrity.py
python3 -m unittest discover -s tests -v

# 3. Расшифровка на Apple Silicon (MLX), NVIDIA GPU (CUDA) или CPU (14 языков + --srt/--vtt)
python3 run_cohere.py --sph cohere_transcribe_2_cuckoo.sph --audio sample.mp3 --lang auto --srt sample.srt
python3 run_cohere.py --sph cohere_transcribe_2_nano_cuckoo.sph --audio sample.wav --lang en

# 4. Локальный OpenAI-совместимый HTTP-сервер (/v1/audio/transcriptions, /v1/models, /health)
python3 server_cohere.py --sph cohere_transcribe_2_cuckoo.sph --port 8000
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.mp3 -F model=cohere-transcribe-2-cuckoo -F response_format=verbose_json

# 5. Воспроизведение сплитов Open ASR Leaderboard v1.18.2 (--streaming без записи кэша на диск)
python3 eval.py --sph cohere_transcribe_2_cuckoo.sph --splits voxpopuli_aa,earnings22_aa_chunked

# 6. Сборка нативного C++17 CPU (и CUDA при наличии nvcc)
cmake -S . -B /tmp/cohere_build -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/cohere_build --parallel
/tmp/cohere_build/cuckoo_cohere --self-test
/tmp/cohere_build/cuckoo_cohere -m cohere_transcribe_2_nano_cuckoo.sph -w sample.wav -l en -t 4
```

Поддерживаемые 14 языков: английский (en), арабский (ar), вьетнамский (vi), греческий (el), испанский (es), итальянский (it), китайский (zh), корейский (ko), немецкий (de), нидерландский (nl), польский (pl), португальский (pt), французский (fr) и японский (ja), плюс автоопределение языка (auto). Русский язык в базовой модели Cohere отсутствует. Флаг `--mode clean` убирает слова-паразиты, `--mode verbatim` (по умолчанию) сохраняет дословную расшифровку.

## Содержимое репозитория

- `article/`: основная статья релиза ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)).
- `run_cohere.py`, `server_cohere.py`, `eval.py` и requirements-файлы: CLI, Python API, OpenAI-совместимый HTTP-сервер и скрипт оценки Open ASR v1.18.2.
- `engine/`: движки Metal/MLX (`metal_mlx/`), нативный CUDA C++17 (`cuda_cpp/`), чистый C++17 CPU (`cpu_cpp/`) и модуль VAD (`vad.py`) со сборкой `CMakeLists.txt`.
- `converter/`: сборщик контейнера ([`convert_cohere_transcribe_2_to_sph.py`](converter/convert_cohere_transcribe_2_to_sph.py)) с пресетами `--preset 2b`, `--preset nano` и опциональным режимом `--h64-gptq`.
- `tests/`: автономные модульные и интеграционные тесты (`python3 -m unittest discover -s tests -v`).
- `cards/`, `docs/`, `verification/`: карточки RU/EN, [спецификация формата](docs/SPH_V30_COHERE_SPEC.md), сертификат метрик и верификатор.

## Цитирование

```bibtex
@misc{zhuk2026coherecuckoo,
  author       = {Zhuk, Igor M.},
  title        = {Cohere Transcribe 2.0 Cuckoo: Data-Free 4-Bit Standalone Builds (2.15B and Nano 456M) for GPU and Pure CPU},
  year         = {2026},
  url          = {https://github.com/Nondual-Observer/cohere-transcribe-2-cuckoo}
}
```

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и открытые проверки.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Код движков, формат контейнера `.sph`, конвертер и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) строго для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён патентными заявками РФ (ФИПС) № 2026137954, № 2026137952, № 2026138012, № 2026138010 и № 2026138007. Атрибуция базовых моделей CohereLabs/cohere-transcribe-2.0 и CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0) сохранена в [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
