# Cohere Transcribe 2.0 Cuckoo (1,15 ГБ 2.15B и 288 МБ Nano)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Веса 2.15B (HF)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo)** · **[Веса Nano (HF)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[Спецификация .sph](docs/SPH_V30_COHERE_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовые модели:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2,15 млрд, Apache-2.0) и [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456 млн, Apache-2.0)  
> **Веса:** [репозиторий 2.15B](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) (`cohere_transcribe_2_cuckoo.sph`) и [репозиторий Nano](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo) (`cohere_transcribe_2_nano_cuckoo.sph`)  
> **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397, № 2026138399.

Cohere Transcribe 2.0 Cuckoo переводит обе версии модели распознавания речи Cohere Transcribe 2.0 (2,15 млрд параметров) и Cohere Transcribe 2.0 Nano (456 млн параметров, 14 языков) в автономные 4-битные контейнеры без дообучения и без калибровочного аудио. Внутри единого файла `.sph` хранятся сжатые веса, свёрнутые в FP64 нормы BatchNorm, точные FP32 мел-фильтры и полный словарь на 16 384 токена, а расчёты на месте без распаковки идут на Apple Silicon (MLX Metal), NVIDIA GPU (CUDA C++17) и чистом CPU (C++17 AVX2 / NEON). Подробный разбор, структура скрытых каналов энкодера и полные протоколы приведены в [статье релиза](article/ARTICLE_RU.md).

![Спецификации модели: Cohere Transcribe 2.0 (2.15B)](cards/card_cohere_cuckoo_01_specs_ru.png)

*Старшая модель Cohere Transcribe 2.0 (2.15B) сжимается с 4,30 ГБ в 16-bit BF16 до единого файла 1,15 ГБ (в 3,74 раза компактнее) при защите лишь трёх структурных якорей и без калибровочных данных.*

![Спецификации модели: Cohere Transcribe 2.0 Nano (456M)](cards/card_cohere_cuckoo_01b_specs_nano_ru.png)

*Компактная Cohere Transcribe 2.0 Nano (456M) уменьшается с 0,91 ГБ до 288 МБ (в 3,16 раза) за счёт data-free подгонки масштаба ALS-5 и 8-битной защиты слоёв conv.pw2 и 4-слойного декодера.*

- **Рабочая память (Cohere 2.0 2.15B на CPU, Apple GPU и NVIDIA GPU):** на Intel Xeon AVX2 без видеокарты автономный движок C++17 снижает пиковое ОЗУ в 3,96 раза (с 5,36 до 1,36 ГБ). На Apple M1 Max GPU активная память падает в 3,33 раза (с 5,17 до 1,55 ГБ), а на NVIDIA Tesla T4 нативный CUDA C++17 сокращает пиковую видеопамять в 3,48 раза (с 4,89 до 1,41 ГБ).

![Рабочая память: Cohere Transcribe 2.0 2.15B (RU)](cards/card_cohere_cuckoo_02_memory_ru.png)

- **Рабочая память (Cohere Nano 456M на CPU, Apple GPU и NVIDIA GPU):** на Intel Xeon AVX2 пиковое ОЗУ падает в 4,23 раза (с 1,97 до 0,47 ГБ). На Apple M1 Max GPU активная память снижается в 3,24 раза (с 1,85 до 0,57 ГБ), а на Tesla T4 пиковая видеопамять сокращается в 2,42 раза (с 1,27 до 0,52 ГБ).

![Рабочая память: Cohere Transcribe 2.0 Nano 456M (RU)](cards/card_cohere_cuckoo_02b_memory_nano_ru.png)

- **Скорость на GPU (Cohere 2.0 2.15B):** на Apple M1 Max GPU движок Cuckoo MLX работает на скорости 42,7x реального времени (в 2,05 раза быстрее официального 16-bit FP16 и в 4,57 раза быстрее штатного BF16). На NVIDIA Tesla T4 нативный CUDA C++17 достигает 49,7x (в 3,33 раза быстрее 16-bit, холодный старт в 39 раз быстрее).

![Скорость GPU: Cohere Transcribe 2.0 2.15B (RU)](cards/card_cohere_cuckoo_03_speed_gpu_ru.png)

- **Скорость на GPU (Cohere Nano 456M):** на Apple M1 Max GPU 288 МБ сборка Cuckoo Nano достигает 108,6x реального времени (в 2,81 раза быстрее 16-bit FP16 и в 4,02 раза быстрее BF16). На NVIDIA Tesla T4 нативный CUDA C++17 показывает 81,4x (в 3,29 раза быстрее 16-bit).

![Скорость GPU: Cohere Transcribe 2.0 Nano 456M (RU)](cards/card_cohere_cuckoo_03c_speed_gpu_nano_ru.png)

- **Скорость на чистом CPU (Intel Xeon 2,0 ГГц AVX2, 1 физ. ядро / 2 потока):** без видеокарты и без Python автономный C++17 AVX2 опережает официальный 16-bit BF16 на обеих моделях: 0,48x против 0,43x на 2.15B и 2,41x против 1,90x на Nano (2,22x против 1,91x на 1 потоке).

![Скорость чистого CPU на Intel Xeon AVX2 (RU)](cards/card_cohere_cuckoo_03b_speed_cpu_ru.png)

- **Open ASR Leaderboard v1.18.2 (версия 2.15B, 69 884 записи, 154,6 ч, 0% обрывов):** по всем 7 открытым сплитам лидерборда data-free Cuckoo 2.15B (1,15 ГБ) держит 4,40% против 4,39% у 4,30 ГБ 16-битного оригинала (+0,01 п.п.), выигрывая VoxPopuli, Earnings-22 и Monsoon при точной ничьей 1,98% на 100-часовом SPGISpeech.

![Бенчмарки Open ASR Leaderboard v1.18.2: 2.15B (RU)](cards/card_cohere_cuckoo_04_open_asr_ru.png)

- **Open ASR Leaderboard v1.18.2 (версия Nano 456M, 69 884 записи, 154,6 ч, 0% обрывов):** относительно опубликованного Cohere среднего по 7 сплитам для 16-bit Nano (5,22%) наша 288 МБ сборка Cuckoo Nano снижает ошибку на 0,15 п.п. до 5,07%, повторяя SPGISpeech (2,18%) и VoxPopuli (1,60%), обходя GigaSpeech (7,32% против 7,33%) и улучшая шумный URGENT 2024 как против таблицы лидерборда (8,70% против 9,82%), так и против нашего контрольного прогона 16-bit Nano с явным `language=en` на Tesla T4 (8,70% против 8,94%).

![Бенчмарки Open ASR Leaderboard v1.18.2: Nano 456M (RU)](cards/card_cohere_cuckoo_04b_open_asr_nano_ru.png)

- **Живая речь и акценты (версия 2.15B, 425 записей, 15 367 слов):** на едином стенде Apple M1 Max по трём открытым диалоговым корпусам (Monsoon-US, LIVA Accented и 41-минутные интервью CORAAL) Cuckoo 2.15B снижает среднюю ошибку на 0,17 п.п. ниже 16-битного оригинала (6,67% против 6,84%, ноль петель). На 50 клипах тишины и шума без внешнего детектора речи Cuckoo 2.15B выдаёт чистую пустую строку в 48 из 50 случаев (96%).

![Живая речь и акценты: 2.15B (RU)](cards/card_cohere_cuckoo_05_conversational_ru.png)

- **Живая речь и акценты (версия Nano 456M, 425 записей, 15 367 слов):** на тех же трёх диалоговых корпусах 288 МБ Cuckoo Nano идёт в пределах 0,11 п.п. от 912 МБ 16-bit Nano (7,77% против 7,66%) и опережает 16-bit Nano на длинных интервью CORAAL (8,45% против 8,50%).

![Живая речь и акценты: Nano 456M (RU)](cards/card_cohere_cuckoo_05b_conversational_nano_ru.png)

## Сводка Open ASR Leaderboard v1.18.2 (100% сплиты, beam = 1)

| Сплит Open ASR (100%) | 16-bit 2.15B ↓ | **Cuckoo 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo Nano ↓** |
| :--- | :---: | :---: | :---: | :---: |
| AMI-Cleaned (7 715) | 6,52% | **6,54%** | 7,70% | 7,73% |
| Earnings-22-Cleaned-AA (341) | 4,27% | **4,17%** | 5,05% | 5,07% |
| GigaSpeech-Cleaned (18 757) | 7,11% | **7,15%** | 7,33% | **7,32%** |
| SPGISpeech clean (39 341) | 1,98% | **1,98%** | 2,18% | **2,18%** |
| URGENT 2024 шум (1 000) | 6,77% | **6,91%** | 9,82% (8,94%*) | **8,70%** |
| Monsoon Indian EN (2 102) | 2,75% | **2,73%** | 2,85% | 2,89% |
| VoxPopuli-Cleaned-AA (628) | 1,34% | **1,31%** | 1,60% | **1,60%** |
| **Среднее по 7 открытым (69 884)** | **4,39%** | **4,40%** | **5,22% (5,09%*)** | **5,07%** |
| URGENT 2024 Clean (1 000) | н/д | **3,86%** | н/д | 4,21% |
| VoiceCodeBench (300) | н/д | **6,91%** | н/д | 7,49% |

*Официальный подсчёт Hugging Face Open ASR Leaderboard v1.18.2 (`kaldialign` со склейкой составных слов, штатный английский нормализатор, режим clean на SPGISpeech и verbatim на остальных сплитах по протоколу Cohere PR #325), жадный режим (beam = 1), 0% здоровых обрывов на всех 142 368 прогонах. Колонки 16-bit 2.15B и 16-bit Nano приведены по опубликованным таблицам Open ASR v1.18 от Cohere; знаком `*` отмечен наш контрольный прогон 16-bit Nano на Tesla T4 с явным `language=en` на URGENT 2024 (8,94% WER, среднее по 7 сплитам 5,09% против 5,07% у Cuckoo Nano). Полный протокол в [`METRICS_CERTIFICATE.json`](verification/METRICS_CERTIFICATE.json).*

## Диалоговые корпуса и проверка на 14 языках

| Набор (100% сплит) | 16-bit 2.15B ↓ | **Cuckoo 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo Nano ↓** |
| :--- | :---: | :---: | :---: | :---: |
| Monsoon-US (382 клипа, WER) | 2,96% | **2,90%** | 3,17% | 3,31% |
| LIVA Accented (39 реплик, WER) | 9,86% | **9,38%** | 11,30% | 11,54% |
| CORAAL DCB/VLD (41 мин, WER) | 7,69% | 7,73% | 8,50% | **8,45%** |
| **Среднее по 3 наборам** | **6,84%** | **6,67%** | **7,66%** | **7,77%** |
| Эталон 28 клипов (14 языков, CER) | 0,000% (28/28) | 0,610% (21/28) | 0,000% (28/28) | 0,451% (19/28) |

*Все 4 модели замерены в одинаковых условиях на Apple M1 Max в режиме verbatim с пунктуацией; CER на 28 эталонных клипах 14 языков посчитан к собственному эталону NeMo каждой базовой модели (`tests/samples.json`). Опциональный режим конвертера (`--h64-gptq`, 116 непересекающихся валидационных клипов) поднимает совпадение 2.15B до 25/28 (0,098% CER) и снижает диалоговый WER до 6,61%, но ухудшает деловые звонки Earnings-22 на +0,20 п.п.; поэтому в релиз выпущены полностью data-free контейнеры.*

## Файлы весов

| Файл | Базовая модель | Точный размер | Сжатие | SHA-256 |
| :--- | :--- | ---: | :---: | :--- |
| `cohere_transcribe_2_cuckoo.sph` | Cohere Transcribe 2.0 (2.15B) | 1,15 ГБ (1 147 592 631 байт) | 3,74x | `4a77e1b8c8781c91b4959d402816c40213741624c0a979781b829a0d23163eb4` |
| `cohere_transcribe_2_nano_cuckoo.sph` | Cohere Transcribe 2.0 Nano (456M) | 288 МБ (288 444 919 байт) | 3,16x | `fae08400c04b28dc55c6a8328d4cb53c324d7aed1b947282cb59b6fb2fc528d1` |

## Движки и быстрый старт

- **Apple Silicon (MLX Metal):** macOS с 8 – 16 ГБ ОЗУ, `pip install -r requirements-mlx.txt`, прямые Metal-ядра без распаковки.
- **NVIDIA GPU (CUDA C++17):** Linux или Windows от 1 ГБ VRAM (Nano) или от 2 ГБ VRAM (2.15B), сборка через `CMakeLists.txt` с CUDA Toolkit.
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

Код движков, формат контейнера `.sph`, конвертер и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) строго для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён патентными заявками РФ (ФИПС) № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397 и № 2026138399. Атрибуция базовых моделей CohereLabs/cohere-transcribe-2.0 и CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0) сохранена в [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
